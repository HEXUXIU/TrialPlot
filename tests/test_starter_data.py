import base64
import unittest
from unittest.mock import patch

from agentic_automl import starter_data


class StarterData(unittest.TestCase):
    def test_metadata_route_does_not_read_select_or_download(self):
        with patch("agentic_automl.starter_data.prepare_text") as text,patch("agentic_automl.starter_data.prepare_images") as image:
            c=starter_data.choices("text-classification")
            self.assertEqual([x["id"] for x in c],["sentiment-practice"])
            self.assertEqual(c[0]["license"],"CC BY 4.0")
            self.assertEqual(c[0]["source_bytes"],84188)
            self.assertEqual(starter_data.choices("image-classification")[0]["id"],"digits-practice")
            self.assertEqual(starter_data.choices("numeric-prediction"),[])
            text.assert_not_called();image.assert_not_called()

    def test_wrong_archive_rejected_before_zip_read(self):
        with patch("agentic_automl.starter_data.ZipFile") as opener:
            for raw in (b"not archive",b"x"*starter_data.TEXT_BYTES):
                with self.assertRaises(ValueError):
                    starter_data.prepare_text(base64.b64encode(raw).decode())
            opener.assert_not_called()

    def test_bundled_source_mismatch_refused_before_creating_images(self):
        try:
            from sklearn.datasets import load_digits
            from PIL import Image
        except ImportError:self.skipTest("optional image support")
        data=load_digits();data.images[0,0,0]=1 if data.images[0,0,0]==0 else 0
        with patch("sklearn.datasets.load_digits",return_value=data),patch.object(Image,"fromarray") as render:
            with self.assertRaisesRegex(ValueError,"differ from reviewed"):
                starter_data.prepare_images()
            render.assert_not_called()
