import hashlib
import unittest
from unittest.mock import patch
from audit_fsdd import affine_key, decode_pcm, enumerate_members, audit, PREFIX


class Inventory:
    def __init__(self):
        self.names=[f"{PREFIX}{d}_speaker{chr(97+s)}_{i}.wav"
                    for s in range(6) for d in range(10) for i in range(50)]
    def namelist(self):
        return self.names
    def __enter__(self):
        return self
    def __exit__(self,*args):
        pass


class FSDDAuditTests(unittest.TestCase):
    def test_affine_integer_key(self):
        a=(0,3,-2,7,5)
        for b in ([2*v+5 for v in a],[-3*v-4 for v in a]):
            self.assertEqual(affine_key(a),affine_key(b))
        self.assertNotEqual(affine_key(a),affine_key(a[:-1]))
        self.assertNotEqual(affine_key(a),affine_key((0,3,-2,8,5)))
        self.assertEqual(affine_key((5,5,5)),affine_key((0,0,0)))
        self.assertNotEqual(affine_key((5,5)),affine_key((5,5,5)))
        self.assertTrue(affine_key((5,5))[1])

    def test_bad_wave(self):
        for raw in (b"",b"RIFF",b"not a wave"):
            with self.subTest(raw=raw),self.assertRaises(ValueError):
                decode_pcm(raw)

    def test_complete_inventory_only(self):
        z=Inventory()
        entries,speakers=enumerate_members(z)
        self.assertEqual(len(entries),3000)
        self.assertEqual(len(speakers),6)
        z.names.append(z.names[0])
        with self.assertRaisesRegex(ValueError,"duplicate"):
            enumerate_members(z)
        z.names.pop();z.names.pop()
        with self.assertRaisesRegex(ValueError,"inventory"):
            enumerate_members(z)

    def test_official_test_never_reads_members(self):
        # An archive-reader spy; no generated media, no real clip read.
        z=Inventory()
        z.getinfo=lambda name:type("Info",(),{"file_size":100})()
        visited=[]
        def read(name):
            self.assertGreaterEqual(int(name.rsplit("_",1)[1].split(".")[0]),5)
            visited.append(name)
            return name.encode()
        z.read=read
        class File:
            def read_bytes(self):return b"archive"
        def stats(raw):
            key=hashlib.sha256(raw).hexdigest()
            return dict(file=key,pcm=key,affine=key,frames=8,constant=False,zero=False,has_saturation_extreme=False)
        with patch("audit_fsdd.ARCHIVE_SHA",hashlib.sha256(b"archive").hexdigest()),patch("audit_fsdd.zipfile.ZipFile",return_value=z),patch("audit_fsdd.keys_and_stats",side_effect=stats):
            result=audit(File())
        self.assertEqual(len(visited),2700)
        self.assertEqual(result["official_test_members_decoded"],0)
        for fold in result["speaker_disjoint_development_folds"]:
            self.assertEqual(fold["records"],{"fit":1800,"review":450,"validation":450})
