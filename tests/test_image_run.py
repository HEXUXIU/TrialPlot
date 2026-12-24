import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    from PIL import Image
except ImportError:
    Image=None
from agentic_automl.image_check import check_image_data
from agentic_automl.image_trial import prepare_image_trial
from agentic_automl.image_run import run_image,feature_matrix,_checked_draft

@unittest.skipUnless(Image is not None and hasattr(os,"O_NOFOLLOW") and os.open in os.supports_dir_fd,
                     "optional image support and descriptor-relative access required")
class ImageRunTest(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.base=Path(td.name)
        self.root=self.base/"images"
        self.root.mkdir()
        self.csv=self.base/"data.csv"
        self.draft=self.base/"draft.json"
        self.out=self.base/"run"
        self.rows=[]
        for i,(source,label,n) in enumerate((s,y,n) for s in ("prep","review")
                    for y in ("a","b") for n in range(20)):
            fn=f"{i}.png"
            pix=bytes([i,15 if label=="a" else 240]*6)
            Image.frombytes("L",(3,4),pix).save(self.root/fn)
            self.rows.append((fn,label,source))
        with self.csv.open("w",newline="") as f:
            csv.writer(f).writerows([("file","answer","source"),*self.rows])

    def prepare(self,view="original-gray",feature_view=None,fit_square=None):
        audit=check_image_data(self.csv,self.root,"file","answer",source_column="source",review_source="review")
        draft,*_=prepare_image_trial(self.csv,self.root,audit,image_view=view,validation_per_category=3,feature_view=feature_view,fit_square=fit_square)
        self.draft.write_text(json.dumps(draft))
        return draft

    def test_square_fit_geometry_and_no_upscale(self):
        import numpy as np
        from agentic_automl.image_check import fit_square_pixels
        # Large landscape: 84x42 -> 28x14 centered at rows 7..20.
        img=Image.new("RGB",(84,42),(10,20,30))
        result=np.frombuffer(fit_square_pixels(img,28,"RGB"),np.uint8).reshape(28,28,3)
        self.assertTrue(np.all(result[:7]==128) and np.all(result[21:]==128))
        np.testing.assert_array_equal(result[7:21],np.tile([10,20,30],(14,28,1)))
        # Small portrait: no invented detail; original 3x5 exact at center.
        src=np.arange(15,dtype=np.uint8).reshape(5,3)
        a=np.frombuffer(fit_square_pixels(Image.fromarray(src),28,"L"),np.uint8).reshape(28,28)
        np.testing.assert_array_equal(a[11:16,12:15],src)
        self.assertEqual(int((a!=128).sum()),15)
        # Extreme aspect ratio still retains at least one row.
        a=np.frombuffer(fit_square_pixels(Image.new("L",(1000,1),50),28,"L"),np.uint8).reshape(28,28)
        self.assertEqual(int((a==50).sum()),28)
        for side in (True,27,128):
            with self.assertRaises(ValueError):
                fit_square_pixels(img,side,"RGB")

    def test_square_fit_mixed_input_replay_and_collision_guard(self):
        import numpy as np
        from agentic_automl.image_run import predict_image,check_image_model
        for i,(name,label,source) in enumerate(self.rows):
            # Distinct colors, mixed >4096-pixel grids, both aspects.
            size=(110,70) if i%2 else (70,110)
            Image.new("RGB",size,(i,10 if label=="a" else 240,20)).save(self.root/name)
        before={p.name:p.read_bytes() for p in self.root.iterdir()}
        with self.assertRaisesRegex(ValueError,"shared image grid"):
            self.prepare("original-rgb")
        d=self.prepare("original-rgb",fit_square=28)
        self.assertEqual((d["width"],d["height"],d["fit_square"]),(28,28,28))
        self.assertEqual(d["resized_pixel_distinctness"]["distinct_retained"],80)
        run_image(self.csv,self.root,self.draft,self.out,8)
        self.assertEqual(before,{p.name:p.read_bytes() for p in self.root.iterdir()})
        fresh=self.base/"square-new";fresh.mkdir()
        path=self.base/"square.csv"
        rows=[]
        for i,label in enumerate(("a","a","b","b")):
            name=f"{i}.png"
            Image.new("RGB",(70,110),(i+100,10 if label=="a" else 240,20)).save(fresh/name)
            rows.append((name,label))
        self._save_fresh_table(path,rows)
        pred=predict_image(self.out,path,fresh)
        self.assertEqual(len(pred["predictions"]),4)
        checked=check_image_model(self.out,self.csv,self.root,path,fresh)
        self.assertEqual(checked["review_records"],4)
        self.assertTrue(checked["resized_pixel_distinctness"]["review_distinct_from_original"])
        # An enlarged copy of a uniform original maps to exactly the same
        # square bytes although original pixel/dimension keys differ.
        Image.new("RGB",(140,220),(0,10,20)).save(fresh/"0.png")
        with patch("joblib.load",side_effect=AssertionError("loaded")):
            with self.assertRaisesRegex(ValueError,"square fit maps 1"):
                check_image_model(self.out,self.csv,self.root,path,fresh)
        # Original draft likewise refuses an exact transformed match.
        Image.new("RGB",(140,220),(0,10,20)).save(self.root/self.rows[20][0])
        with self.assertRaisesRegex(ValueError,"fitting into a square makes 2"):
            self.prepare("original-rgb",fit_square=28)
        mf=self.out/"image-manifest.json"
        c=json.loads(mf.read_text());c["config"]["fit_square"]=32;mf.write_text(json.dumps(c))
        with patch("joblib.load",side_effect=AssertionError("loaded")):
            with self.assertRaisesRegex(ValueError,"invalid saved square"):
                predict_image(self.out,path,fresh)

    def test_color_distribution_opt_in_roundtrip_and_no_silent_switch(self):
        import numpy as np
        from agentic_automl.image_features import color_descriptor,color_texture
        from agentic_automl.image_run import predict_image,read_image_bundle
        for i,(name,label,source) in enumerate(self.rows):
            a=np.random.default_rng(i).integers(0,128,size=(64,64,3),dtype=np.uint8)
            a[...,0 if label=="a" else 1]+=128
            Image.fromarray(a).save(self.root/name)
        for view,dimension in (("color-distribution",200),("color-and-texture",290)):
            d=self.prepare("original-rgb",view,fit_square=64)
            self.assertEqual(d["feature_view"],view)
            self.assertEqual(d["selected_feature_distinctness"]["distinct_retained"],80)
            out=self.base/view
            r=run_image(self.csv,self.root,self.draft,out,8)
            self.assertEqual(r["review"]["correct"],40)
            self.assertEqual(r["selected_recipe"],view+"_rbf")
            _,config,_=read_image_bundle(out);self.assertEqual(config["feature_view"],view)
            path=self.base/"color-predict.csv"
            path.write_text("file\n0.png\n20.png\n")
            self.assertEqual(predict_image(out,path,self.root)["predictions"],["a","b"])
            a=np.stack([np.asarray(Image.open(self.root/name)) for name,_,_ in self.rows])
            a=np.concatenate((a,a))
            direct=color_texture(a)
            np.testing.assert_array_equal(color_descriptor(a),direct[0])
            expected=direct[0] if view=="color-distribution" else direct[2]
            actual=feature_matrix([v.tobytes() for v in a],64,64,3,view)
            self.assertEqual(actual.shape,(160,dimension))
            np.testing.assert_array_equal(actual,expected)
        # Small RGB intensity changes can disappear in a coarse color bin.
        for i,(name,label,source) in enumerate(self.rows):
            Image.new("RGB",(64,64),(i,0,0)).save(self.root/name)
        with self.assertRaisesRegex(ValueError,"retained pictures identical to the model"):
            self.prepare("original-rgb","color-distribution",fit_square=64)

    def test_color_distribution_rejects_non_rgb_view(self):
        with self.assertRaisesRegex(ValueError,"color distribution features currently require"):
            self.prepare("original-gray","color-distribution",fit_square=28)

    def test_explicit_feature_views_roundtrip(self):
        import numpy as np
        import joblib
        from agentic_automl.image_features import features
        from agentic_automl.image_run import predict_image,read_image_bundle
        for i,(name,label,source) in enumerate(self.rows):
            a=np.zeros((32,32,3),np.uint8)
            a[:]=i
            if label=="a": a[:,8:16]=230
            else: a[8:16,:]=230
            a+=np.random.default_rng(i).integers(0,16,size=a.shape,dtype=np.uint8)
            Image.fromarray(a).save(self.root/name)
        for view,recipe,dim in (("shape","hog",324),("pixels-and-shape","raw_hog",3396)):
            self.prepare("original-rgb",view)
            out=self.base/view
            r=run_image(self.csv,self.root,self.draft,out,8)
            self.assertEqual(r["review"]["correct"],40)
            self.assertEqual(len(r["validation"]),1)
            _,c,_=read_image_bundle(out)
            self.assertEqual(c["feature_view"],view)
            path=self.base/"prediction.csv"
            path.write_text("file\n"+self.rows[0][0]+"\n"+self.rows[20][0]+"\n")
            self.assertEqual(predict_image(out,path,self.root)["predictions"],["a","b"])
            array=np.stack([np.asarray(Image.open(self.root/name)) for name,_,_ in self.rows])
            array=np.concatenate((array,array,array))
            actual=feature_matrix([a.tobytes() for a in array],32,32,3,view)
            np.testing.assert_array_equal(actual,features(array,recipe))
            self.assertEqual(actual.shape,(240,dim))
            manifest=out/"image-manifest.json"
            data=json.loads(manifest.read_text())
            data["config"]["feature_view"]="unknown"
            manifest.write_text(json.dumps(data))
            with patch("joblib.load",side_effect=AssertionError("loaded")):
                with self.assertRaisesRegex(ValueError,"invalid saved image feature view"):
                    predict_image(out,path,self.root)

    def test_shape_draft_distinguishes_pixel_and_feature_matches(self):
        # Different solid colors have identical zero gradient features,
        # although every original pixel key is distinct.
        for i,(name,label,source) in enumerate(self.rows):
            Image.new("RGB",(32,32),(i,0,0)).save(self.root/name)
        audit=check_image_data(self.csv,self.root,"file","answer",source_column="source",review_source="review")
        self.assertEqual(audit["exact_decoded_rgb"]["distinct"],80)
        with patch("agentic_automl.image_run._recipes",side_effect=AssertionError("training")):
            with self.assertRaisesRegex(ValueError,r"80 retained pictures identical to the model .*1 groups, 1 with different"):
                self.prepare("original-rgb","shape")
        # Refusal does not remove files or labels.
        with self.assertRaisesRegex(ValueError,"retained pictures identical to the model"):
            self.prepare("original-rgb","pixels-and-shape")
        self.assertFalse(self.out.exists())
        self.assertEqual(len(list(self.root.iterdir())),80)
        self.assertEqual(self.prepare("original-rgb")["retained_records"],80)

    def test_shape_fresh_review_refuses_feature_match_before_load(self):
        import numpy as np
        from agentic_automl.image_run import check_image_model
        for i,(name,label,source) in enumerate(self.rows):
            a=np.zeros((32,32,3),np.uint8)
            a[:]=i
            if i:
                if label=="a": a[:,8:16]=230
                else: a[8:16,:]=230
                a+=np.random.default_rng(i).integers(0,16,size=a.shape,dtype=np.uint8)
            Image.fromarray(a).save(self.root/name)
        self.prepare("original-rgb","shape")
        run_image(self.csv,self.root,self.draft,self.out,8)
        fresh=self.base/"other";fresh.mkdir()
        path=self.base/"other.csv"
        rows=[]
        for i,label in enumerate(("a","a","b","b")):
            fn=f"{i}.png"
            Image.new("RGB",(32,32),(150+i,0,0)).save(fresh/fn)
            rows.append((fn,label))
        self._save_fresh_table(path,rows)
        before={p.name:p.read_bytes() for p in self.out.iterdir()}
        with patch("joblib.load",side_effect=AssertionError("loaded")):
            with self.assertRaisesRegex(ValueError,"maps 4 new records to representations in the original set and 4"):
                check_image_model(self.out,self.csv,self.root,path,fresh)
        self.assertEqual(before,{p.name:p.read_bytes() for p in self.out.iterdir()})

    def test_shape_plan_refuses_unvalidated_grid(self):
        with self.assertRaisesRegex(ValueError,"shape features currently require"):
            self.prepare("original-gray","shape")

    def test_fit_export_and_reloaded_exact_pixel_recount(self):
        import joblib
        import numpy as np
        self.prepare()
        report=run_image(self.csv,self.root,self.draft,self.out,8)
        self.assertEqual([report[k] for k in ("training_records","validation_records","review_records")],[16,6,40])
        self.assertEqual(report["review"]["correct"],40)
        self.assertEqual(report["constant_answer_reference_review"]["balanced_accuracy"],.5)
        manifest=json.loads((self.out/"image-manifest.json").read_text())
        self.assertEqual(manifest["config"]["channels"],1)
        self.assertIn("Pillow",manifest["dependencies"])
        split=np.load(self.out/"split.npz",allow_pickle=False)
        self.assertTrue(set(split["acquired"])<=set(split["training_pool"]))
        self.assertTrue(all(self.rows[i][2]=="prep" for i in split["acquired"]))
        self.assertTrue(all(self.rows[i][2]=="review" for i in split["review"]))
        loaded=joblib.load(self.out/"image-model.joblib")
        arr=np.asarray([np.asarray(Image.open(self.root/self.rows[i][0])).flatten()
                        for i in split["review"]],dtype=np.float32)/255
        pred=loaded["model"].predict(arr)
        self.assertEqual(sum(self.rows[i][1]==p for i,p in zip(split["review"],pred)),40)
        self.assertNotIn('"a"',json.dumps(report))
        self.assertNotIn("0.png",json.dumps(report))

    def test_snapshot_pixel_values_no_reopen_after_check(self):
        import numpy as np
        self.prepare("original-rgb")
        d,rows,parts,_=_checked_draft(self.csv,self.root,self.draft)
        self.assertEqual(rows[0][4],bytes([0,0,0,15,15,15]*6))
        self.assertEqual(feature_matrix([rows[0][4]],3,4,3).shape,(1,36))
        np.testing.assert_array_equal(feature_matrix([rows[0][4]],3,4,3),
                    np.array([[0,0,0,15,15,15]*6],dtype=np.float32)/np.float32(255))
        checked=(d,rows,parts,{"cross_source":[],"repeated":[]})
        # The worker consumes the same byte buffers even if a later file
        # change happens immediately after the successful audit.
        Image.new("L",(3,4),255).save(self.root/"0.png")
        with patch("agentic_automl.image_run._checked_draft",return_value=checked):
            r=run_image(self.csv,self.root,self.draft,self.out,8)
        self.assertEqual(r["review"]["correct"],40)
        with self.assertRaisesRegex(ValueError,"changed"):
            run_image(self.csv,self.root,self.draft,self.base/"another",8)
        self.assertFalse((self.base/"another").exists())

    def test_invalid_budget_draft_and_mutated_pixels_refused_before_fit(self):
        self.prepare()
        with patch("agentic_automl.image_run._recipes",side_effect=AssertionError("fit called")):
            for n in [7,True,18]:
                with self.assertRaisesRegex(ValueError,"training images"):
                    run_image(self.csv,self.root,self.draft,self.out,n)
            d=json.loads(self.draft.read_text());d["width"]+=1
            self.draft.write_text(json.dumps(d))
            with self.assertRaisesRegex(ValueError,"choices or partition"):
                run_image(self.csv,self.root,self.draft,self.out,8)
            self.prepare()
            Image.new("L",(3,4),255).save(self.root/"0.png")
            with self.assertRaisesRegex(ValueError,"changed"):
                run_image(self.csv,self.root,self.draft,self.out,8)
        self.assertFalse(self.out.exists())
        with self.assertRaisesRegex(ValueError,"agreed input"):
            feature_matrix([b"short"],3,4,3)

    def test_prediction_two_file_handoff_and_row_order(self):
        import shutil
        import subprocess
        import sys
        from agentic_automl.image_run import predict_image
        self.prepare()
        run_image(self.csv,self.root,self.draft,self.out,8)
        portable=self.base/"portable";portable.mkdir()
        for name in ("image-model.joblib","image-manifest.json"):
            shutil.copyfile(self.out/name,portable/name)
        fresh=self.base/"fresh";fresh.mkdir()
        Image.frombytes("L",(3,4),bytes([125,240]*6)).save(fresh/"b.png")
        Image.frombytes("L",(3,4),bytes([126,15]*6)).save(fresh/"a.png")
        table=self.base/"new.csv"
        table.write_text("file\nb.png\na.png\nb.png\n")
        before={p.name:p.read_bytes() for p in portable.iterdir()}
        # Original file and training images no longer available.
        shutil.rmtree(self.root);self.csv.unlink()
        self.assertEqual(predict_image(portable,table,fresh)["predictions"],["b","a","b"])
        r=subprocess.run([sys.executable,"-m","agentic_automl","predict-image","--bundle",str(portable),
                   "--csv",str(table),"--root",str(fresh),"--trust-local-model"],
                   capture_output=True,text=True,check=True)
        self.assertEqual(json.loads(r.stdout)["predictions"],["b","a","b"])
        self.assertEqual(before,{p.name:p.read_bytes() for p in portable.iterdir()})

    def test_invalid_input_and_manifest_stop_before_deserializing(self):
        from agentic_automl.image_run import predict_image
        self.prepare();run_image(self.csv,self.root,self.draft,self.out,8)
        path=self.base/"test.csv"
        Image.new("L",(4,3)).save(self.root/"wrong-grid.png")
        Image.new("RGB",(3,4)).save(self.root/"wrong-mode.png")
        Image.new("L",(3,4)).save(self.root/"profile.png",icc_profile=b"x")
        path.write_text("file\n0.png\n")
        with patch("joblib.load",side_effect=AssertionError("loaded")):
            for filename,reason in [("wrong-grid.png","saved input grid"),
                    ("wrong-mode.png","grayscale"),("profile.png","color profiles"),("../unknown.png","relative"),
                    ("missing.png","missing")]:
                path.write_text("file\n"+filename+"\n")
                with self.assertRaisesRegex(ValueError,reason):
                    predict_image(self.out,path,self.root)
            path.write_text("file\n0.png\n")
            mf=self.out/"image-manifest.json"
            original=mf.read_text()
            config=json.loads(original);config["config"]["channels"]=True
            mf.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError,"invalid fixed-grid"):
                predict_image(self.out,path,self.root)
            config=json.loads(original);config["dependencies"]["Pillow"]="different"
            mf.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError,"versions differ"):
                predict_image(self.out,path,self.root)
            mf.write_text(original)
            model=self.out/"image-model.joblib"
            model.write_bytes(model.read_bytes()+b"tampered")
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                predict_image(self.out,path,self.root)

    def _fresh_labelled(self):
        f=self.base/"fresh";f.mkdir()
        rows=[]
        for i,y in enumerate(("a","a","b","b")):
            file=f"{i}.png"
            Image.frombytes("L",(3,4),bytes([100+i,15 if y=="a" else 240]*6)).save(f/file)
            rows.append((file,y))
        p=self.base/"new.csv"
        self._save_fresh_table(p,rows)
        return f,p,rows

    def _save_fresh_table(self,path,rows):
        with path.open("w",newline="") as f:
            csv.writer(f).writerows([("file","answer"),*rows])

    def test_new_labelled_batch_all_scored_no_changes(self):
        from agentic_automl.image_run import check_image_model
        self.prepare();run_image(self.csv,self.root,self.draft,self.out,8)
        fresh,p,rows=self._fresh_labelled()
        before={f.name:f.read_bytes() for f in self.out.iterdir()}
        # Mislabel one otherwise positive image: see error counts, not automatic fit.
        Image.frombytes("L",(3,4),bytes([104,240]*6)).save(fresh/"error.png")
        self._save_fresh_table(p,rows+[("error.png","a")])
        with patch("agentic_automl.image_run._recipes",side_effect=AssertionError("fit called")):
            r=check_image_model(self.out,self.csv,self.root,p,fresh)
        self.assertEqual(r["review_records"],5)
        self.assertEqual(r["review"]["correct"],4)
        self.assertAlmostEqual(r["review"]["balanced_accuracy"],(2/3+1)/2)
        self.assertEqual(before,{f.name:f.read_bytes() for f in self.out.iterdir()})
        self.assertNotIn('"a"',json.dumps(r))

    def test_reencoded_old_unused_pixels_and_repeats_refused_before_load(self):
        from agentic_automl.image_run import check_image_model
        import numpy as np
        from PIL import PngImagePlugin
        self.prepare();run_image(self.csv,self.root,self.draft,self.out,8)
        fresh,p,rows=self._fresh_labelled()
        split=np.load(self.out/"split.npz",allow_pickle=False)
        unused=next(i for i in split["training_pool"] if i not in split["acquired"])
        old=self.rows[unused][0]
        meta=PngImagePlugin.PngInfo();meta.add_text("change","different bytes")
        Image.open(self.root/old).save(fresh/"old.png",pnginfo=meta)
        self.assertNotEqual((self.root/old).read_bytes(),(fresh/"old.png").read_bytes())
        Image.open(fresh/"0.png").save(fresh/"repeat.png",pnginfo=meta)
        with patch("joblib.load",side_effect=AssertionError("loaded")):
            for bad,reason in [(rows+[("old.png","a")],"match decoded pixels"),
                (rows+[("repeat.png","a")],"repeated decoded pixels"),
                (rows[:-1],"at least two"),
                ([(rows[0][0],"unknown"),*rows[1:]],"unfamiliar categories")]:
                self._save_fresh_table(p,bad)
                with self.assertRaisesRegex(ValueError,reason):
                    check_image_model(self.out,self.csv,self.root,p,fresh)
            self._save_fresh_table(p,rows)
            # Metadata-only change to the original file still changes the bound snapshot.
            Image.open(self.root/old).save(self.root/old,pnginfo=meta)
            with self.assertRaisesRegex(ValueError,"saved fingerprints"):
                check_image_model(self.out,self.csv,self.root,p,fresh)
