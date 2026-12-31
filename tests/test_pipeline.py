import unittest
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from heart_model import FEATURES, build_pipeline, input_frame

EXAMPLE = {"Age":40,"Sex":"M","ChestPainType":"ATA","RestingBP":120,"Cholesterol":200,"FastingBS":0,"RestingECG":"Normal","MaxHR":150,"ExerciseAngina":"N","Oldpeak":1.0,"ST_Slope":"Up"}

class PipelineTests(unittest.TestCase):
    def test_raw_input_and_unknown_category(self):
        bundle=joblib.load(Path(__file__).resolve().parents[1]/"heart_pipeline.joblib")
        pipeline=bundle["pipeline"]
        for example in (EXAMPLE, EXAMPLE | {"Cholesterol":0,"RestingBP":0}, EXAMPLE | {"ChestPainType":"unseen"}):
            frame=input_frame(example)
            self.assertEqual(list(frame.columns), FEATURES)
            self.assertIn(int(pipeline.predict(frame)[0]),(0,1))
            self.assertAlmostEqual(float(pipeline.predict_proba(frame).sum()),1.0)

    def test_preprocessor_fitted_only_to_training_inputs(self):
        rows=[EXAMPLE | {"Age":35+i,"RestingBP":0 if i==0 else 120+i,"Cholesterol":0 if i==1 else 200+i,"Sex":"F" if i%2 else "M"} for i in range(12)]
        train=pd.DataFrame(rows)
        pipeline=build_pipeline(LogisticRegression(max_iter=1000)).fit(train,np.arange(12)%2)
        transform=pipeline.named_steps["preprocess"]
        imputer=transform.named_transformers_["zero_missing"].named_steps["impute"]
        before=imputer.statistics_.copy()
        pipeline.predict(input_frame(EXAMPLE | {"RestingBP":240,"Cholesterol":699}))
        np.testing.assert_array_equal(before,imputer.statistics_)
        np.testing.assert_allclose(before,[np.median(train.loc[train.RestingBP!=0,"RestingBP"]),np.median(train.loc[train.Cholesterol!=0,"Cholesterol"])])

    def test_missing_feature_rejected(self):
        with self.assertRaises(ValueError):input_frame({"Age":35})

if __name__=="__main__":unittest.main()
