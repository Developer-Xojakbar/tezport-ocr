import unittest

from src.get_info import get_info


class ContainerIsoCodeTests(unittest.TestCase):
    def test_codes_with_the_same_display_type_stay_distinct(self):
        for code in ("45G0", "45G1"):
            with self.subTest(code=code):
                info = get_info(["MSCU1234566", code], "container", [0.9, 1.0])
                self.assertEqual(info, {
                    "number": "MSCU1234566",
                    "type": "40HC",
                    "isoCode": code,
                    "scores_mean": 95.0,
                })

    def test_iso_code_uses_the_same_ocr_corrections_as_type(self):
        info = get_info(["unknown", "22c1"], "container")
        self.assertEqual((info["isoCode"], info["type"]), ("22G1", "20DC"))

    def test_missing_or_unknown_code(self):
        for texts, detect in [([], None), ([], "container"), (["99Z9"], "container")]:
            with self.subTest(texts=texts, detect=detect):
                info = get_info(texts, detect)
                self.assertEqual((info["isoCode"], info["type"]), ("", ""))

    def test_car_response_is_unchanged(self):
        self.assertEqual(get_info(["ABC123"], "car"), {"car": "ABC123", "scores_mean": 0})
