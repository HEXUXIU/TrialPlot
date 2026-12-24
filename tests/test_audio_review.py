import unittest
from unittest.mock import patch
import numpy as np

from agentic_automl.audio_review import check_audio_model,_check_new_sources


class AudioReviewTest(unittest.TestCase):
    def setUp(self):
        # Abstract row metadata, no sound generation or playback.
        self.old=[("f"+str(i),"p"+str(i),str(i%2),"original","a"+str(i),None) for i in range(8)]
        self.new=[("nf"+str(i),"np"+str(i),str(i%2),"new","na"+str(i),None) for i in range(8)]
        self.labels=["0","1"]
        self.config={"categories":self.labels,"view":"mfcc"}
        self.draft={"audit":{"target_column":"answer","source_column":"source"}}
        self.stats={"csv_sha256":"csv","ordered_audio_bytes_sha256":"audio"}

    def test_source_and_content_overlap_are_refused(self):
        for index,value in ((3,"original"),(0,self.old[-1][0]),(1,self.old[-1][1]),(4,self.old[-1][4])):
            rows=list(self.new)
            r=list(rows[-1]);r[index]=value;rows[-1]=tuple(r)
            with self.subTest(index=index),self.assertRaises(ValueError):
                _check_new_sources(self.old,rows,self.labels)
        self.assertEqual(_check_new_sources(self.old,self.new,self.labels),["new"])

    def test_repeated_or_missing_answers_are_refused(self):
        for rows in (self.new+[self.new[0]],self.new[:2],self.new[:7]+[("x","y","unknown","new","z",None)]):
            with self.assertRaises(ValueError):
                _check_new_sources(self.old,rows,self.labels)

    def test_representation_overlap_before_model_load(self):
        x=np.ones((8,79)) # invented feature array, not audio
        with patch("agentic_automl.audio_review.read_audio_bundle",return_value=({"model_sha256":"model"},self.config,b"unused")),patch(
                "agentic_automl.audio_review._original_trial",return_value=(self.draft,self.old)),patch(
                "agentic_automl.audio_review.audio_inputs",return_value=(self.stats,self.new,x)),patch(
                "agentic_automl.audio_review.AcousticFeatures",return_value=lambda pcm:{"mfcc":np.ones(79)}),patch(
                "agentic_automl.audio_review.checked_audio_predictions") as predict:
            with self.assertRaisesRegex(ValueError,"feature representation"):
                check_audio_model(None,None,None,None,None)
            predict.assert_not_called()

    def test_review_uses_predictions_once_and_reports_counts(self):
        x=np.arange(8*79,dtype=float).reshape(8,79)
        with patch("agentic_automl.audio_review.read_audio_bundle",return_value=({"model_sha256":"model"},self.config,b"unused")),patch(
                "agentic_automl.audio_review._original_trial",return_value=(self.draft,self.old)),patch(
                "agentic_automl.audio_review.audio_inputs",return_value=(self.stats,self.new,x)),patch(
                "agentic_automl.audio_review.AcousticFeatures",return_value=lambda pcm:{"mfcc":np.full(79,-1.)}),patch(
                "agentic_automl.audio_review.checked_audio_predictions",return_value=["0"]*8) as predict:
            r=check_audio_model(None,None,None,None,None)
            predict.assert_called_once()
        self.assertEqual(r["review"]["correct"],4)
        self.assertEqual(r["review"]["balanced_accuracy"],.5)
        self.assertEqual(r["new_source_count"],1)
        self.assertFalse(r["training_started"])
