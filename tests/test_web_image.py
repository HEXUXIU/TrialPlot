import base64
import io
import os
import unittest
from unittest.mock import patch

from agentic_automl import web_image

try:
    from PIL import Image
except ImportError:
    Image = None


class AuditBounds(unittest.TestCase):
    def test_empty_excess_and_nonimage_rejected(self):
        for groups in (None, [], [["x"]], [[],["x"]], [["x"]]*9, [["x"]*64,["x"]],
                       [["not base64"],["a"]], [["aGVsbG8="],["a"]], [[123],["a"]]):
            with self.subTest(groups=str(groups)[:50]), self.assertRaises(ValueError):
                web_image.audit(groups)

    def test_concurrency_slot_is_released_after_failure(self):
        self.assertTrue(web_image._SLOT.acquire(blocking=False))
        try:
            with self.assertRaisesRegex(ValueError,"in progress"):
                web_image.audit([["x"],["y"]])
        finally:
            web_image._SLOT.release()

    @unittest.skipUnless(Image and os.open in os.supports_dir_fd,"native image extras required")
    def test_aggregate_cleanup_after_success_and_failure(self):
        f = io.BytesIO()
        Image.new("RGB",(3,2),(10,30,50)).save(f,"PNG")
        content=base64.b64encode(f.getvalue()).decode()
        seen=[]
        native=web_image.check_image_data
        def check(sheet, root, *args):
            seen.append(root)
            return native(sheet, root, *args)
        with patch.object(web_image,"check_image_data",side_effect=check):
            result=web_image.audit([[content],[content]])
            bad=base64.b64encode(f.getvalue()[:9]).decode()
            with self.assertRaises(ValueError):web_image.audit([[content],[bad]])
        self.assertEqual(result["exact_decoded_rgb"]["groups_with_conflicting_known_answers"],1)
        self.assertTrue(all(not path.exists() for path in seen))
        self.assertFalse(result["training_started"])
