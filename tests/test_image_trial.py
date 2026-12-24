import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    from PIL import Image,PngImagePlugin
except ImportError:
    Image=None

from agentic_automl.image_check import check_image_data
from agentic_automl.image_trial import prepare_image_trial

@unittest.skipUnless(Image is not None and hasattr(os,"O_NOFOLLOW") and os.open in os.supports_dir_fd,
                     "optional image support and descriptor-relative access required")
class ImageTrialTest(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder=Path(temp.name)
        self.root=self.folder/"images"
        self.root.mkdir()
        self.table=self.folder/"table.csv"
        self.audit=self.folder/"audit.json"
        self.rows=[]
        for i,(source,label,n) in enumerate((s,y,n) for s in ("prep","review")
                    for y in ("a","b") for n in range(20)):
            fn=f"{i}.png"
            Image.new("L",(3,4),i).save(self.root/fn)
            self.rows.append((fn,label,source))

    def save(self,rows=None,source="review"):
        with self.table.open("w",newline="") as f:
            csv.writer(f).writerows([("file","answer","source"),*(self.rows if rows is None else rows)])
        a=check_image_data(self.table,self.root,"file","answer",source_column="source",review_source=source)
        self.audit.write_text(json.dumps(a))
        return a

    def draft(self,a,**kwargs):
        return prepare_image_trial(self.table,self.root,a,
                    image_view=kwargs.pop("image_view","original-gray"),
                    validation_per_category=kwargs.pop("validation_per_category",3),**kwargs)

    def test_full_pixel_groups_excluded_explicitly_and_accounted(self):
        rows=self.rows+[("0.png","a","prep"),("1.png","a","review")]
        a=self.save(rows)
        with self.assertRaisesRegex(ValueError,"repeated pixels"):
            self.draft(a,exclude_cross_source_repeats=True)
        with self.assertRaisesRegex(ValueError,"multiple sources"):
            self.draft(a,one_per_pixel_group=True)
        draft,records,parts,excluded=self.draft(a,one_per_pixel_group=True,exclude_cross_source_repeats=True)
        self.assertEqual(excluded,{"cross_source":[1,81],"repeated":[80]})
        self.assertEqual([len(parts[k]) for k in ("training_pool","validation","review")],[33,6,40])
        self.assertEqual(sorted(i for v in (*parts.values(),*excluded.values()) for i in v),list(range(82)))
        keys=[{records[i][1] for i in v} for v in parts.values()]
        self.assertTrue(all(not a&b for i,a in enumerate(keys) for b in keys[i+1:]))
        self.assertTrue(all(records[i][3]=="review" for i in parts["review"]))
        self.assertEqual((draft["width"],draft["height"],draft["channels"]),(3,4,1))
        self.assertNotIn('"a"',json.dumps(draft))
        self.assertNotIn("0.png",json.dumps(draft))
        self.assertFalse(draft["training_started"])

    def test_conflict_or_drift_fail_even_when_repeat_choices_set(self):
        a=self.save(self.rows+[("0.png","b","prep")])
        with self.assertRaisesRegex(ValueError,"conflicting answers"):
            self.draft(a,one_per_pixel_group=True,exclude_cross_source_repeats=True)
        a=self.save()
        info=PngImagePlugin.PngInfo();info.add_text("extra","changed bytes")
        Image.new("L",(3,4),0).save(self.root/"0.png",pnginfo=info)
        with self.assertRaisesRegex(ValueError,"contents or audited choices changed"):
            self.draft(a)
        a=self.save()
        self.table.write_bytes(self.table.read_bytes()+b"0.png,a,prep\n")
        with self.assertRaisesRegex(ValueError,"changed"):
            self.draft(a)

    def test_input_view_and_fixed_grid_are_explicit(self):
        a=self.save(source=None)
        with self.assertRaisesRegex(ValueError,"explicitly choose"):
            self.draft(a)
        with self.assertRaisesRegex(ValueError,"eight distinct training"):
            self.draft(a,validation_per_category=36,review_per_category=2)
        d,_,parts,_=self.draft(a,image_view="original-rgb",review_per_category=4)
        self.assertEqual(d["channels"],3)
        self.assertEqual([len(parts[k]) for k in ("training_pool","validation","review")],[66,6,8])
        Image.new("RGB",(3,4),(1,2,3)).save(self.root/"0.png")
        a=self.save()
        with self.assertRaisesRegex(ValueError,"grayscale files"):
            self.draft(a)
        self.assertEqual(self.draft(a,image_view="original-rgb")[0]["channels"],3)
        Image.new("L",(4,4),0).save(self.root/"0.png")
        a=self.save()
        with self.assertRaisesRegex(ValueError,"shared image grid"):
            self.draft(a)
        Image.new("L",(3,4),0).save(self.root/"0.png",icc_profile=b"nonempty")
        a=self.save()
        with self.assertRaisesRegex(ValueError,"color profiles"):
            self.draft(a)
        # Keeping an identical grid of 65x65 pixels must not silently resize.
        for i,row in enumerate(self.rows):
            Image.new("L",(65,65),i).save(self.root/row[0])
        a=self.save()
        with self.assertRaisesRegex(ValueError,"4096 pixels"):
            self.draft(a)

    def test_cli_read_only_without_ml_or_sockets(self):
        a=self.save()
        before={p.name:p.read_bytes() for p in self.root.iterdir()}
        program="""
import sys
class NoML:
    def find_spec(self,name,*args):
        if name.split('.')[0] in {'numpy','sklearn','joblib','scipy','threadpoolctl','pandas'}:
            raise AssertionError(name)
sys.meta_path.insert(0,NoML())
def no_network(event,args):
    if event.startswith('socket.'): raise AssertionError(event)
sys.addaudithook(no_network)
from agentic_automl.__main__ import main
main()
"""
        r=subprocess.run([sys.executable,"-c",program,"draft-image","--csv",str(self.table),
                         "--root",str(self.root),"--audit",str(self.audit),"--image-view","original-gray",
                         "--validation-per-category","3"],check=True,capture_output=True,text=True)
        self.assertEqual(json.loads(r.stdout),self.draft(a)[0])
        self.assertEqual(r.stderr,"")
        self.assertEqual(before,{p.name:p.read_bytes() for p in self.root.iterdir()})
