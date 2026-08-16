import unittest

from kalshiwx.experiment_calibration import Prediction
from kalshiwx.market_correction import MarketProbabilityCorrector


def events():
    output = []
    for index in range(30):
        winner = index % 2
        records = []
        for bucket in range(2):
            records.append({
                "market": {
                    "ticker": f"E{index}-B{bucket}",
                    "result": "yes" if bucket == winner else "no",
                    "strike_type": "less" if bucket == 0 else "greater",
                },
                "quote": {"yes_ask": 0.55, "no_ask": 0.55},
            })
        output.append({
            "row": Prediction(
                date=f"2023-01-{index % 28 + 1:02d}",
                actual=70,
                prediction=70,
                baseline=69,
                site="austin",
                kind="high",
            ),
            "records": records,
            "model_probabilities": {
                records[0]["market"]["ticker"]: 0.6,
                records[1]["market"]["ticker"]: 0.4,
            },
            "market_probabilities": {
                records[0]["market"]["ticker"]: 0.5,
                records[1]["market"]["ticker"]: 0.5,
            },
            "distribution_mean_f": 70,
            "distribution_sigma_f": 2,
        })
    return output


class MarketCorrectionTests(unittest.TestCase):
    def test_fit_and_event_prediction_normalize(self):
        values = events()
        model = MarketProbabilityCorrector().fit(values)
        prediction = model.predict_event(values[0])
        self.assertAlmostEqual(sum(prediction.values()), 1.0)
        self.assertEqual(set(prediction), set(values[0]["model_probabilities"]))


if __name__ == "__main__":
    unittest.main()
