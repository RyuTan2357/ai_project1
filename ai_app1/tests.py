import json
import urllib.error
from unittest import mock

from django.test import TestCase

from .engine import ga, gemini, lot, simulation
from .models import ChoiceLog, ParkingSlot, PreferenceRequest, TrainedModel


class LotGeometryTests(TestCase):
    def test_forty_slots_with_frontend_ids(self):
        self.assertEqual(len(lot.SLOTS), 40)
        self.assertEqual(lot.SLOT_IDS[0], "A-01")
        self.assertEqual(lot.SLOT_IDS[-1], "D-10")

    def test_features_are_normalised(self):
        for sid in lot.SLOT_IDS:
            for v in lot.slot_features(sid, set()):
                self.assertGreaterEqual(v, 0.0)
                self.assertLessEqual(v, 1.0)

    def test_clearance_drops_when_neighbours_taken(self):
        self.assertEqual(lot.clearance_score(lot.SLOT_BY_ID["B-05"], set()), 1.0)
        self.assertEqual(lot.clearance_score(lot.SLOT_BY_ID["B-05"], {"B-04", "B-06"}), 0.0)

    def test_occupied_slots_never_recommended(self):
        occ = set(lot.SLOT_IDS[:39])
        ranked = lot.score_slots(occ, (1, 1, 1))
        self.assertEqual([r[0] for r in ranked], [lot.SLOT_IDS[39]])


class SimulationTests(TestCase):
    def test_same_seed_same_lot(self):
        self.assertEqual(simulation.generate_occupancy(600, seed=5),
                         simulation.generate_occupancy(600, seed=5))

    def test_peak_fuller_than_night(self):
        self.assertGreater(len(simulation.generate_occupancy(600, seed=1)),
                           len(simulation.generate_occupancy(120, seed=1)))


class DriverModelTests(TestCase):
    def test_full_lot_with_app_costs_nothing(self):
        d = simulation.sample_driver(__import__("random").Random(1))
        self.assertEqual(simulation.guided(d, set(lot.SLOT_IDS), None), (0.0, True))

    def test_driver_accepts_their_own_best_slot(self):
        rng = __import__("random").Random(2)
        occ = simulation.generate_fill(0.5, seed=3)
        d = simulation.sample_driver(rng)
        best = lot.score_slots(occ, d.weights)[0][0]
        self.assertTrue(simulation.guided(d, occ, best)[1])

    def test_cruise_parks_in_a_free_slot(self):
        rng = __import__("random").Random(4)
        for rate in (0.1, 0.5, 0.9):
            occ = simulation.generate_fill(rate, seed=5)
            dist, sid = simulation.cruise(simulation.sample_driver(rng), occ)
            self.assertGreater(dist, 0)
            self.assertNotIn(sid, occ)


class GATests(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        data = simulation.generate_training_set(400, seed=11)
        cls.train_set, cls.test = data[:300], ga.prepare(data[300:])
        cls.result = ga.train(cls.train_set, ga.GAConfig(population=20, generations=15, seed=2))

    def test_app_saves_search_distance_on_held_out_data(self):
        r = ga.evaluate(self.result.weights, self.test)
        self.assertGreater(r["fitness"], 0.3)
        self.assertGreater(r["acceptance"], 0.6)

    def test_ga_beats_single_factor_rules(self):
        ga_fit = ga.evaluate(self.result.weights, self.test)["fitness"]
        b = ga.baselines(self.test)
        self.assertGreater(ga_fit, b["nearest_to_gate"]["fitness"])
        self.assertGreater(ga_fit, b["nearest_to_building"]["fitness"])

    def test_fitness_history_never_decreases_with_elitism(self):
        h = self.result.history_best
        self.assertEqual(h, sorted(h))

    def test_sweep_covers_empty_to_full(self):
        rows = ga.sweep(self.result.weights, per_level=10, seed=1)
        self.assertEqual([r["fill_pct"] for r in rows], list(range(0, 101, 10)))
        self.assertEqual(rows[-1]["app_m"], 0.0)
        self.assertIsNone(rows[-1]["acceptance_pct"])


class GeminiFallbackTests(TestCase):
    def test_indonesian_hurry_and_luggage(self):
        out = gemini.interpret("saya telat dan bawa laptop berat", api_key="")
        self.assertEqual(out["source"], "fallback")
        self.assertGreater(out["multipliers"]["walk"], 1.0)
        self.assertGreater(out["multipliers"]["drive"], 1.0)

    def test_neutral_text_keeps_weights(self):
        out = gemini.interpret("halo", api_key="")
        self.assertEqual(out["multipliers"], {"drive": 1.0, "walk": 1.0, "clearance": 1.0, "obvious": 1.0})

    def test_first_visit_prefers_obvious_slot(self):
        out = gemini.interpret("pertama kali ke kampus", api_key="")
        self.assertGreater(out["multipliers"]["obvious"], 1.5)

    def test_multipliers_are_clamped(self):
        self.assertEqual(gemini._clamp(99), gemini.MULT_MAX)
        self.assertEqual(gemini._clamp("bad"), 1.0)

    def test_failed_gemini_call_falls_back(self):
        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
            out = gemini.interpret("new driver", api_key="some-key")
        self.assertEqual(out["source"], "fallback")
        self.assertIn("error", out)


    def test_malformed_gemini_reply_falls_back(self):
        resp = mock.MagicMock()
        resp.__enter__.return_value = resp
        resp.read.return_value = json.dumps({"candidates": [{"content": {"parts": [{"text": "[1, 2]"}]}}]}).encode()
        with mock.patch("urllib.request.urlopen", return_value=resp):
            out = gemini.interpret("late", api_key="some-key")
        self.assertEqual(out["source"], "fallback")

    def test_dropped_connection_falls_back(self):
        import http.client
        with mock.patch("urllib.request.urlopen", side_effect=http.client.RemoteDisconnected("bye")):
            out = gemini.interpret("late", api_key="some-key")
        self.assertEqual(out["source"], "fallback")

    def test_gemini_response_is_parsed_and_clamped(self):
        fake = {"candidates": [{"content": {"parts": [{"text": json.dumps(
            {"drive": 5, "walk": 1.5, "clearance": 0.1, "obvious": 1, "reason": "ok"})}]}}]}
        resp = mock.MagicMock()
        resp.__enter__.return_value = resp
        resp.read.return_value = json.dumps(fake).encode()
        with mock.patch("urllib.request.urlopen", return_value=resp):
            out = gemini.interpret("anything", api_key="some-key")
        self.assertTrue(out["source"].startswith("gemini:"))
        self.assertEqual(out["multipliers"], {"drive": 3.0, "walk": 1.5, "clearance": 0.25, "obvious": 1.0})


@mock.patch.dict("os.environ", {"GEMINI_API_KEY": ""})
class ApiTests(TestCase):
    def post(self, url, body=None):
        return self.client.post(url, data=json.dumps(body or {}), content_type="application/json")

    def test_index_page_renders(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, "Smart Parking")
        self.assertIn("csrftoken", r.cookies)

    def test_lot_endpoint_creates_slots(self):
        r = self.client.get("/api/lot/").json()
        self.assertEqual(r["total"], 40)
        self.assertEqual(ParkingSlot.objects.count(), 40)

    def test_simulate_is_reproducible(self):
        a = self.post("/api/lot/simulate/", {"hour": 10, "seed": 9}).json()
        b = self.post("/api/lot/simulate/", {"hour": 10, "seed": 9}).json()
        self.assertEqual(a["slots"], b["slots"])

    def test_toggle_and_bad_slot(self):
        before = self.client.get("/api/lot/").json()["slots"][0]["occupied"]
        after = self.post("/api/lot/slot/A-01/toggle/").json()["slots"][0]["occupied"]
        self.assertNotEqual(before, after)
        self.assertEqual(self.post("/api/lot/slot/Z-99/toggle/").status_code, 400)

    def test_fill_any_level(self):
        for fill, free in ((0, 40), (50, 20), (100, 0)):
            r = self.post("/api/lot/simulate/", {"fill": fill, "seed": 3}).json()
            self.assertEqual(r["free"], free)

    def test_full_lot_recommends_nothing(self):
        self.post("/api/lot/simulate/", {"fill": 100})
        r = self.post("/api/recommend/").json()
        self.assertTrue(r["lot_full"])
        self.assertIsNone(r["best"])

    def test_recommendation_includes_trip_and_is_free(self):
        self.post("/api/lot/simulate/", {"fill": 70, "seed": 8})
        rec = self.post("/api/recommend/").json()
        self.assertIn("co2_g", rec["best"]["trip"])
        occ = {s["id"] for s in self.client.get("/api/lot/").json()["slots"] if s["occupied"]}
        self.assertNotIn(rec["best"]["id"], occ)

    def test_train_then_recommend_uses_trained_weights(self):
        m = self.post("/api/model/train/", {"samples": 80, "generations": 6, "population": 8, "seed": 1}).json()
        self.assertTrue(m["trained"])
        self.assertEqual(len(m["sweep"]), 11)
        self.assertEqual(TrainedModel.objects.filter(is_active=True).count(), 1)
        rec = self.post("/api/recommend/").json()
        self.assertEqual(rec["weights"], m["weights"])

    def test_interpret_logs_request(self):
        r = self.post("/api/interpret/", {"text": "I'm late for class"}).json()
        self.assertAlmostEqual(sum(r["weights"].values()), 1.0, places=3)
        self.assertEqual(PreferenceRequest.objects.count(), 1)

    def test_interpret_requires_text(self):
        self.assertEqual(self.post("/api/interpret/", {"text": " "}).status_code, 400)

    def test_choice_logged_with_real_acceptance(self):
        rec = self.post("/api/recommend/").json()["best"]["id"]
        r = self.post("/api/choices/", {"slot_id": rec, "recommended_slot": rec}).json()
        self.assertEqual(ChoiceLog.objects.count(), 1)
        self.assertEqual(r["real_acceptance"], {"count": 1, "rate": 1.0})

    def test_non_numeric_weights_are_400(self):
        r = self.post("/api/recommend/", {"weights": {"drive": "abc"}})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.post("/api/choices/", {"slot_id": "A-01", "weights": [1, 2]}).status_code, 400)

    def test_validation_errors_are_400(self):
        self.assertEqual(self.post("/api/model/train/", {"generations": 9999}).status_code, 400)
        self.assertEqual(self.client.post("/api/recommend/", data="not json",
                                          content_type="application/json").status_code, 400)
        self.assertEqual(self.client.get("/api/recommend/").status_code, 405)
