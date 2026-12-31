"""Run the real Streamlit app and submit representative input values."""
import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

class StreamlitTests(unittest.TestCase):
    def test_prediction_from_app(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("Model classification:" in x.value for x in app.info))
        self.assertTrue(any(x.label == "Model score for class 1" for x in app.metric))
        app.selectbox[0].set_value("F"); app.selectbox[1].set_value("ASY"); app.number_input[1].set_value(0)
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)
        self.assertTrue(any("Model classification:" in x.value for x in app.info))

if __name__ == "__main__": unittest.main()
