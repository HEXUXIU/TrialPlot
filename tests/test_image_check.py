import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

try:
    from PIL import Image, PngImagePlugin
except ImportError:
    Image = None
from agentic_automl.image_check import check_image_data

@unittest.skipUnless(Image is not None and hasattr(os,"O_NOFOLLOW") and os.open in os.supports_dir_fd,
                     "optional image support and descriptor-relative file access required")
class ImageCheckTest(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.base=Path(t.name)
        self.root=self.base/"images"
        self.root.mkdir()
        self.table=self.base/"table.csv"

    def save(self,rows,source=True):
        header=["file","answer"]+(["source"] if source else [])
        with self.table.open("w",newline="",encoding="utf-8") as f:
            csv.writer(f).writerows([header,*rows])

    def audit(self,source=True,review="review"):
        return check_image_data(self.table,self.root,"file","answer",
             source_column="source" if source else None,review_source=review if source else None)

    def test_bytes_pixels_groups_and_counts(self):
        im=Image.new("L",(3,4),17)
        im.save(self.root/"first.png")
        (self.root/"copy.png").write_bytes((self.root/"first.png").read_bytes())
        extra=PngImagePlugin.PngInfo()
        extra.add_text("private","never report")
        im.convert("RGB").save(self.root/"other.png",pnginfo=extra)
        Image.new("RGB",(4,3),(17,17,17)).save(self.root/"shape.png")
        self.save([("first.png","a","prep"),("copy.png","a","prep"),
                   ("other.png","b","review"),("shape.png","","review")])
        before={x.name:x.read_bytes() for x in self.root.iterdir()}
        r=self.audit()
        self.assertEqual(r["records"],4)
        self.assertEqual(r["blank_answers"],1)
        self.assertEqual(r["exact_file"]["distinct"],3)
        self.assertEqual(r["exact_decoded_rgb"]["distinct"],2)
        self.assertEqual(r["exact_decoded_rgb"]["groups_with_conflicting_known_answers"],1)
        self.assertEqual(r["exact_decoded_rgb"]["records_in_overlapping_groups"],3)
        self.assertEqual(r["source_partitions"]["reserved_source"]["records"],2)
        self.assertEqual(r["total_decoded_pixels"],48)
        self.assertEqual(r["image_modes"],{"L":2,"RGB":2})
        self.assertEqual(r,self.audit())
        self.assertEqual(before,{x.name:x.read_bytes() for x in self.root.iterdir()})
        self.assertNotIn("first.png",json.dumps(r))
        self.assertNotIn('"a"',json.dumps(r))
        # Image bytes change but decoded pixels do not.
        im.save(self.root/"first.png",pnginfo=extra)
        r2=self.audit()
        self.assertEqual(r["csv_sha256"],r2["csv_sha256"])
        self.assertNotEqual(r["ordered_image_bytes_sha256"],r2["ordered_image_bytes_sha256"])
        self.assertEqual(r["exact_decoded_rgb"],r2["exact_decoded_rgb"])

    def test_traversal_symlinks_fifo_and_formats(self):
        Image.new("RGB",(2,2)).save(self.base/"outside.png")
        (self.root/"link.png").symlink_to(self.base/"outside.png")
        (self.root/"outside").symlink_to(self.base,target_is_directory=True)
        os.mkfifo(self.root/"fifo.png")
        (self.root/"bad.png").write_bytes(b"not image")
        Image.new("RGB",(2,2)).save(self.root/"wrong.png",format="JPEG")
        for path in ("../outside.png",str(self.base/"outside.png"),"outside/outside.png",
                     "link.png","fifo.png","bad.png","wrong.png","C:/outside.png",
                     "https://outside.png","missing.png"):
            with self.subTest(path=path):
                self.save([(path,"a")],source=False)
                with self.assertRaisesRegex(ValueError,"line 2"):
                    self.audit(source=False)

    def test_unsupported_modes_orientation_and_bounds(self):
        Image.new("RGBA",(2,2)).save(self.root/"rgba.png")
        exif=Image.Exif();exif[274]=6
        Image.new("RGB",(2,2)).save(self.root/"rotate.jpg",exif=exif)
        Image.new("RGB",(2,2)).save(self.root/"multi.png",save_all=True,
             append_images=[Image.new("RGB",(2,2),(255,255,255))],duration=100)
        Image.new("RGB",(2,3)).save(self.root/"good.png")
        Image.new("L",(2,2)).save(self.root/"gray.jpg")
        for path,reason in (("rgba.png","opaque"),("rotate.jpg","orientation"),("multi.png","single-frame")):
            self.save([(path,"a")],source=False)
            with self.assertRaisesRegex(ValueError,reason):
                self.audit(source=False)
        self.save([("good.png","a")],source=False)
        for name,value,reason in (("MAX_IMAGE_PIXELS",5,"pixel limit"),
             ("MAX_TOTAL_PIXELS",5,"pixel limit"),("MAX_IMAGE_BYTES",5,"file limit"),("MAX_TOTAL_BYTES",5,"combined")):
            with patch("agentic_automl.image_check."+name,value):
                with self.assertRaisesRegex(ValueError,reason):
                    self.audit(source=False)
        self.save([("good.png","a"),("gray.jpg","b")],source=False)
        with patch("agentic_automl.image_check.MAX_IMAGE_ROWS",1):
            with self.assertRaisesRegex(ValueError,"too many records"):
                self.audit(source=False)
        self.assertEqual(self.audit(source=False)["records"],2)

    def test_offline_audit_no_training_imports(self):
        Image.new("RGB",(3,2)).save(self.root/"image.png")
        self.save([("image.png","a")],source=False)
        program="""
import sys
class NoTraining:
    def find_spec(self,name,*args):
        if name.split('.')[0] in {'numpy','sklearn','joblib','scipy','pandas','threadpoolctl'}:
            raise AssertionError(name)
sys.meta_path.insert(0,NoTraining())
def no_network(event,args):
    if event.startswith('socket.'):
        raise AssertionError(event)
sys.addaudithook(no_network)
from agentic_automl.__main__ import main
main()
"""
        result=subprocess.run([sys.executable,"-c",program,"check-image-data","--csv",str(self.table),
              "--root",str(self.root),"--image-column","file","--target","answer"],check=True,capture_output=True,text=True)
        self.assertFalse(json.loads(result.stdout)["training_started"])
        self.assertEqual(result.stderr,"")

    def test_truncated_and_large_header_fail_without_reading_pixels(self):
        Image.new("RGB",(10,10)).save(self.root/"full.png")
        payload=(self.root/"full.png").read_bytes()
        (self.root/"truncated.png").write_bytes(payload[:len(payload)//2])
        self.save([("truncated.png","a")],source=False)
        with self.assertRaisesRegex(ValueError,"cannot decode"):
            self.audit(source=False)
        self.save([("full.png","a")],source=False)
        # Force the Pillow warning path deterministically on a tiny image.
        with patch("PIL.Image.MAX_IMAGE_PIXELS",60):
            with self.assertRaisesRegex(ValueError,"cannot decode"):
                self.audit(source=False)
