"""Tests for the missing-sensor adjudication boundary and reviewable evidence.

Covers the production defect family described in the chlorination screening issue:

* simultaneous multi-probe + sparger-DP loss must be adjudicated ``sensor_blackout``
  with weight ``0.0`` and excluded from weights, fold, gradients, and reconciliation;
* a single missing channel is handled as missing (check skipped) and must never
  fabricate a thermocouple jump (high-temperature furnace bed-temp dropout);
* the boundary threshold is configurable and emits per-charge evidence with the
  rule revision for later review;
* recipe-version cutover keeps per-microbatch and whole-batch weight books identical.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.request import Request, urlopen

from rutile_chlor_acc.chlor_charge.contracts import ChlorinatorCharge, WindowPolicy
from rutile_chlor_acc.chlor_charge.service import ingest_charge_batch
from rutile_chlor_acc.coke_normalize.contracts import NormalizedCharge
from rutile_chlor_acc.coke_normalize.service import load_schema_from_file, normalize_slot_batch
from rutile_chlor_acc.conv_bench.service import run_missing_sensor_boundary_checks
from rutile_chlor_acc.http_api import create_http_server
from rutile_chlor_acc.pipeline import ChlorinatorPipeline, PipelineConfig
from rutile_chlor_acc.sparger_watch.contracts import (
    SAFETY_WATCH_CHANNELS,
    ReactorSafetyRule,
)
from rutile_chlor_acc.sparger_watch.service import (
    adjudicate_charge,
    evaluate_charge_batch,
    load_safety_rule_from_file,
    merge_rule_patch,
    weights_map_from_report,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
RULES_PATH = CONFIG_DIR / "reactor_rules.json"
BOUNDS_PATH = CONFIG_DIR / "feedstock_bounds.json"

BASE_TS = 1_745_000_000_000


def _norm(seq: int, **overrides: object) -> NormalizedCharge:
    base = dict(
        canonical_key=f"CLF-01|CMP-MISS|{BASE_TS + seq * 1000:015d}|{seq:08d}",
        sort_tuple=("CLF-01", "CMP-MISS", BASE_TS + seq * 1000, seq),
        furnace_id="CLF-01",
        recipe_version="rcp-2026.04-v1",
        active_mask=True,
        features=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        missing_flags=(False,) * 6,
        extreme_flags=(False,) * 6,
        target_conversion=0.918,
        raw_tio2_grade_pct=92.4,
        raw_coke_ratio=0.245,
        raw_bed_temp_c=965.0,
        raw_sparger_dp_kpa=24.0,
        raw_cl2_gauge_kpa=118.0,
        raw_cl2_vel_mps=0.34,
        prev_bed_temp_c=962.0,
        sensor_missing=(),
    )
    base.update(overrides)
    return NormalizedCharge(**base)


def _charge_dict(seq: int, **overrides: object) -> dict[str, object]:
    item: dict[str, object] = dict(
        furnace_id=f"CLF-0{(seq % 4) + 1}",
        campaign_id="CMP-MISS-EO",
        cycle_ts_ms=BASE_TS + seq * 12_000,
        charge_seq=seq,
        ore_kg=1200.0,
        coke_kg=294.0,
        cl2_gauge_kpa=118.0,
        bed_temp_c=965.0,
        o2_cl2_ratio=0.068,
        tio2_grade_pct=92.4,
        chlorine_vel_mps=0.34,
        sparger_dp_kpa=24.0,
        ticl4_conversion=0.918,
        recipe_version="rcp-2026.04-v1",
        is_padded=False,
        prev_bed_temp_c=962.0,
    )
    item.update(overrides)
    return item


class TestMissingSensorAdjudication(unittest.TestCase):
    def setUp(self) -> None:
        self.rule = load_safety_rule_from_file(RULES_PATH)
        self.schema = load_schema_from_file(BOUNDS_PATH)
        self.assertEqual(self.rule.sensor_blackout_min_missing, 2)
        self.assertEqual(self.rule.sensor_watch_channels, SAFETY_WATCH_CHANNELS)

    def test_full_bundle_blackout_is_zero_weight_with_evidence(self) -> None:
        blackout = _norm(
            1,
            raw_bed_temp_c=None,
            raw_sparger_dp_kpa=None,
            raw_cl2_gauge_kpa=None,
            raw_cl2_vel_mps=None,
            prev_bed_temp_c=None,
            sensor_missing=SAFETY_WATCH_CHANNELS,
        )
        decision = adjudicate_charge(blackout, self.rule)
        self.assertEqual(decision.verdict, "sensor_blackout")
        self.assertEqual(decision.weight, 0.0)
        self.assertIn("sensor_bundle_blackout", decision.reasons)
        self.assertEqual(set(decision.missing_channels), set(SAFETY_WATCH_CHANNELS))

        report = evaluate_charge_batch([blackout, _norm(2)], self.rule)
        self.assertEqual(report.blackout_count, 1)
        self.assertEqual(report.blocked_count, 1)
        self.assertEqual(report.full_weight_count, 1)
        self.assertEqual(report.missing_policy["sensor_blackout_min_missing"], 2)
        credential = report.missing_data_evidence[0]
        self.assertEqual(credential.disposition, "sensor_blackout")
        self.assertEqual(credential.missing_count, 4)
        self.assertEqual(credential.blackout_threshold, 2)
        self.assertEqual(credential.rule_revision, self.rule.rule_revision)
        self.assertEqual(credential.weight, 0.0)
        # The serialized report carries per-decision credentials for review.
        serialized = report.as_dict()
        self.assertEqual(serialized["blackout_count"], 1)
        self.assertTrue(any(d["verdict"] == "sensor_blackout" for d in serialized["decisions"]))
        self.assertEqual(len(serialized["missing_data_evidence"]), 2)
        self.assertEqual(weights_map_from_report(report)[blackout.canonical_key], 0.0)

    def test_blackout_contract_without_declared_flags_still_honors_none_raw(self) -> None:
        # Hand-built contracts (or older callers) that only null the raw fields
        # must be recognized as missing rather than raising on None comparisons.
        blackout = _norm(
            3,
            raw_bed_temp_c=None,
            raw_sparger_dp_kpa=None,
            raw_cl2_gauge_kpa=None,
            raw_cl2_vel_mps=None,
        )
        decision = adjudicate_charge(blackout, ReactorSafetyRule())
        self.assertEqual(decision.verdict, "sensor_blackout")
        self.assertEqual(decision.weight, 0.0)

    def test_single_bed_temp_missing_on_hot_furnace_does_not_fabricate_spike(self) -> None:
        hot_missing = _norm(
            4,
            furnace_id="CLF-02",
            raw_bed_temp_c=None,
            prev_bed_temp_c=1085.0,
            sensor_missing=("bed_temp_c",),
        )
        decision = adjudicate_charge(hot_missing, self.rule)
        self.assertEqual(decision.verdict, "healthy")
        self.assertEqual(decision.weight, 1.0)
        self.assertEqual(decision.missing_channels, ("bed_temp_c",))
        self.assertNotIn("thermocouple_spike", decision.reasons)
        self.assertNotIn("bed_temp_out_of_bounds", decision.reasons)

        # Control: a real hot current reading with the same previous temperature
        # must still trigger the fly-point interception.
        real_spike = _norm(5, raw_bed_temp_c=1085.0, prev_bed_temp_c=940.0)
        spike_decision = adjudicate_charge(real_spike, self.rule)
        self.assertEqual(spike_decision.weight, 0.0)
        self.assertIn("thermocouple_spike", spike_decision.reasons)

    def test_single_dp_or_gauge_dropout_skips_only_its_own_check(self) -> None:
        dp_drop = _norm(6, raw_sparger_dp_kpa=None, sensor_missing=("sparger_dp_kpa",))
        d_dp = adjudicate_charge(dp_drop, self.rule)
        self.assertEqual(d_dp.verdict, "healthy")
        self.assertEqual(d_dp.weight, 1.0)
        self.assertFalse(any(code.startswith("sparger_") for code in d_dp.reasons))

        gauge_drop = _norm(7, raw_cl2_gauge_kpa=None, sensor_missing=("cl2_gauge_kpa",))
        d_gauge = adjudicate_charge(gauge_drop, self.rule)
        self.assertEqual(d_gauge.verdict, "healthy")
        self.assertNotIn("cl2_pressure_violation", d_gauge.reasons)

        vel_drop = _norm(8, raw_cl2_vel_mps=None, sensor_missing=("chlorine_vel_mps",))
        d_vel = adjudicate_charge(vel_drop, self.rule)
        self.assertEqual(d_vel.verdict, "healthy")
        self.assertNotIn("fluidization_stall", d_vel.reasons)

        report = evaluate_charge_batch([dp_drop, gauge_drop, vel_drop], self.rule)
        self.assertEqual(report.single_missing_count, 3)
        self.assertEqual(report.blackout_count, 0)
        self.assertEqual(report.full_weight_count, 3)

    def test_sentinel_values_are_missing_channels_not_physical_violations(self) -> None:
        # Sentinel-coded channel loss must be isolated by normalization and then
        # adjudicated as missing rather than as a physical bound violation.
        slots, _ = ingest_charge_batch(
            [ChlorinatorCharge(
                furnace_id="CLF-01", campaign_id="CMP-MISS", cycle_ts_ms=BASE_TS + 9000,
                charge_seq=9, ore_kg=1200.0, coke_kg=294.0, cl2_gauge_kpa=-999.0,
                bed_temp_c=965.0, o2_cl2_ratio=0.068, tio2_grade_pct=92.4,
                chlorine_vel_mps=0.34, sparger_dp_kpa=24.0, ticl4_conversion=0.918,
                prev_bed_temp_c=962.0,
            )],
            WindowPolicy(BASE_TS - 60_000, BASE_TS + 1_000_000),
        )
        normalized, _ = normalize_slot_batch(slots, self.schema)
        decision = adjudicate_charge(normalized[0], self.rule)
        self.assertEqual(decision.weight, 1.0)
        self.assertEqual(decision.missing_channels, ("cl2_gauge_kpa",))
        self.assertNotIn("cl2_pressure_violation", decision.reasons)

    def test_normalization_preserves_sensor_missingness_without_imputation(self) -> None:
        charge = ChlorinatorCharge(
            furnace_id="CLF-01", campaign_id="CMP-MISS", cycle_ts_ms=BASE_TS + 10000,
            charge_seq=10, ore_kg=1200.0, coke_kg=294.0, cl2_gauge_kpa=None,
            bed_temp_c=None, o2_cl2_ratio=0.068, tio2_grade_pct=None,
            chlorine_vel_mps=None, sparger_dp_kpa=None, ticl4_conversion=0.918,
            prev_bed_temp_c=None,
        )
        slots, _ = ingest_charge_batch(
            [charge], WindowPolicy(BASE_TS - 60_000, BASE_TS + 1_000_000)
        )
        normalized, _ = normalize_slot_batch(slots, self.schema)
        item = normalized[0]
        self.assertEqual(
            set(item.sensor_missing),
            {"bed_temp_c", "sparger_dp_kpa", "cl2_gauge_kpa", "chlorine_vel_mps"},
        )
        self.assertIsNone(item.raw_bed_temp_c)
        self.assertIsNone(item.raw_sparger_dp_kpa)
        self.assertIsNone(item.raw_cl2_gauge_kpa)
        self.assertIsNone(item.raw_cl2_vel_mps)
        decision = adjudicate_charge(item, self.rule)
        self.assertEqual(decision.verdict, "sensor_blackout")
        self.assertEqual(decision.weight, 0.0)

    def test_missing_flags_vector_alone_prevents_fabricated_jump(self) -> None:
        # Legacy direct-contract style: the flag vector marks bed temperature
        # missing while the raw slot still carries a nominal placeholder and the
        # previous reading is hot (1085). The jump must not be fabricated.
        hot = _norm(
            13, raw_bed_temp_c=965.0, prev_bed_temp_c=1085.0,
            missing_flags=(False, False, True, False, False, False),
        )
        decision = adjudicate_charge(hot, self.rule)
        self.assertEqual(decision.verdict, "healthy")
        self.assertEqual(decision.weight, 1.0)
        self.assertEqual(decision.missing_channels, ("bed_temp_c",))
        self.assertNotIn("thermocouple_spike", decision.reasons)

        # Two flag-declared watch losses are a blackout even when raw fields hold
        # numeric placeholders.
        blind = _norm(
            14, raw_bed_temp_c=965.0, raw_cl2_gauge_kpa=118.0,
            missing_flags=(False, True, True, False, False, False),
        )
        blind_decision = adjudicate_charge(blind, self.rule)
        self.assertEqual(blind_decision.verdict, "sensor_blackout")
        self.assertEqual(blind_decision.weight, 0.0)
        self.assertEqual(set(blind_decision.missing_channels), {"bed_temp_c", "cl2_gauge_kpa"})

    def test_blackout_threshold_is_configurable(self) -> None:
        two_missing = _norm(
            11, raw_bed_temp_c=None, raw_sparger_dp_kpa=None,
            sensor_missing=("bed_temp_c", "sparger_dp_kpa"),
        )
        strict_rule = merge_rule_patch(self.rule, {"sensor_blackout_min_missing": 3}, next_revision="rule-strict")
        self.assertEqual(strict_rule.sensor_blackout_min_missing, 3)
        decision = adjudicate_charge(two_missing, strict_rule)
        self.assertEqual(decision.verdict, "healthy")
        self.assertEqual(decision.weight, 1.0)
        report = evaluate_charge_batch([two_missing], strict_rule)
        self.assertEqual(report.missing_data_evidence[0].disposition, "multi_channel_missing_degraded")
        self.assertEqual(report.blackout_count, 0)

        strict_two = merge_rule_patch(self.rule, {"sensor_blackout_min_missing": 1}, next_revision="rule-tight")
        single = _norm(12, raw_bed_temp_c=None, sensor_missing=("bed_temp_c",))
        tight_decision = adjudicate_charge(single, strict_two)
        self.assertEqual(tight_decision.verdict, "sensor_blackout")
        self.assertEqual(tight_decision.weight, 0.0)

        with self.assertRaises(ValueError):
            ReactorSafetyRule(sensor_blackout_min_missing=0).validate()
        with self.assertRaises(ValueError):
            ReactorSafetyRule(sensor_blackout_min_missing=99).validate()

    def test_fault_replay_boundary_helper_passes_all_credentials(self) -> None:
        ok, details = run_missing_sensor_boundary_checks(self.schema, self.rule)
        self.assertTrue(ok, msg=json.dumps(details["checks"], ensure_ascii=False))
        self.assertTrue(all(details["checks"].values()))
        self.assertEqual(len(details["evidence"]), 4)


class TestPipelineMissingDataAndVersionConsistency(unittest.TestCase):
    def _pipeline(self, db_path: str = ":memory:") -> ChlorinatorPipeline:
        return ChlorinatorPipeline(PipelineConfig(db_path=db_path, config_dir=CONFIG_DIR))

    def test_blackout_excluded_from_pipeline_weights_reconciliation_and_checkpoint(self) -> None:
        pipeline = self._pipeline()
        try:
            payload = [
                _charge_dict(1),
                _charge_dict(2, furnace_id="CLF-02"),
                _charge_dict(3, furnace_id="CLF-03", bed_temp_c=None, sparger_dp_kpa=None,
                             cl2_gauge_kpa=None, chlorine_vel_mps=None, prev_bed_temp_c=None),
                _charge_dict(4, furnace_id="CLF-04"),
                _charge_dict(5),
                _charge_dict(6, furnace_id="CLF-02"),
            ]
            result = pipeline.align_charge_dicts(
                payload, idempotency_key="missing-e2e-1", shard_id="missing-shard-1", slice_size=2,
            )
            health = result["sparger_health"]
            self.assertEqual(health["blackout_count"], 1)
            blackout_decision = next(d for d in health["decisions"]
                                     if d["canonical_key"].endswith("|00000003"))
            self.assertEqual(blackout_decision["verdict"], "sensor_blackout")
            self.assertEqual(blackout_decision["weight"], 0.0)

            recon = result["weight_reconciliation"]
            self.assertTrue(recon["screening_books_consistent"], msg=recon["notes"])
            self.assertTrue(recon["version_reset_closure_consistent"])
            self.assertTrue(recon["micro_whole_buffer_match"])
            self.assertTrue(recon["weight_totals_consistent"])
            self.assertEqual(recon["decision_weight_sum"], 5.0)
            self.assertEqual(recon["fold_active_count"], 5)
            self.assertEqual(recon["residual_active_count"], 5)
            self.assertEqual(recon["residual_weight_sum"], 5.0)
            self.assertEqual(result["residuals"]["active_count"], 5)
            self.assertEqual(result["residuals"]["total_weight"], 5.0)
            self.assertEqual(result["advance"]["active_count"], 5)
            self.assertEqual(result["advance"]["total_weight"], 5.0)
            self.assertEqual(result["checkpoint"]["active_count"], 5)
            self.assertEqual(result["checkpoint"]["total_weight"], 5.0)
            self.assertEqual(result["fold_summary"]["merged_state"]["active_count"], 5)
            self.assertEqual(result["fold_summary"]["merged_state"]["total_weight"], 5.0)

            # Evidence is durable in the shard ledger payload for later review/replay.
            row = pipeline.repository._conn.execute(
                "SELECT shard_payload_json FROM shard_ledger WHERE shard_id = ?", ("missing-shard-1",)
            ).fetchone()
            stored = json.loads(row["shard_payload_json"])
            self.assertIn("sparger_health", stored)
            self.assertEqual(stored["sparger_health"]["blackout_count"], 1)
            self.assertTrue(stored["sparger_health"]["missing_data_evidence"])
        finally:
            pipeline.close()

    def test_file_backed_ledger_persists_screening_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "missing_evidence.sqlite3")
            pipeline = self._pipeline(db_path)
            try:
                payload = [
                    _charge_dict(21),
                    _charge_dict(22, bed_temp_c=None, sparger_dp_kpa=None,
                                 cl2_gauge_kpa=None, chlorine_vel_mps=None),
                ]
                result = pipeline.align_charge_dicts(
                    payload, idempotency_key="missing-file-1", shard_id="missing-file-shard",
                    slice_size=1,
                )
                self.assertTrue(result["weight_reconciliation"]["weight_totals_consistent"])
                self.assertEqual(result["checkpoint"]["active_count"], 1)
            finally:
                pipeline.close()

            # Reopen the database like an operator audit would and inspect the credential.
            import sqlite3

            conn = sqlite3.connect(db_path)
            try:
                row = conn.execute(
                    "SELECT rules_json FROM safety_rules ORDER BY seq DESC LIMIT 1"
                ).fetchone()
                self.assertIsNotNone(row)
                ledger = conn.execute(
                    "SELECT shard_payload_json FROM shard_ledger WHERE shard_id = ?",
                    ("missing-file-shard",),
                ).fetchone()
                stored = json.loads(ledger[0])
                self.assertEqual(stored["sparger_health"]["blackout_count"], 1)
                ev = stored["sparger_health"]["missing_data_evidence"][-1]
                self.assertEqual(ev["disposition"], "sensor_blackout")
                self.assertEqual(ev["rule_revision"], "rule-v1")
            finally:
                conn.close()

    def test_recipe_version_cutover_microbatch_and_whole_batch_books_match(self) -> None:
        pipeline = self._pipeline()
        try:
            v1 = [_charge_dict(31 + i, recipe_version="rcp-2026.04-v1",
                               cycle_ts_ms=BASE_TS + i * 12_000) for i in range(4)]
            v2 = [_charge_dict(41 + i, recipe_version="rcp-2026.05-v2",
                               cycle_ts_ms=BASE_TS + 600_000 + i * 12_000) for i in range(4)]
            r1 = pipeline.align_charge_dicts(
                v1, idempotency_key="cut-v1-test", shard_id="cut-v1-shard", slice_size=2,
            )
            r2 = pipeline.align_charge_dicts(
                v2, idempotency_key="cut-v2-test", shard_id="cut-v2-shard", slice_size=3,
            )
            for label, result, version in (
                ("v1", r1, "rcp-2026.04-v1"),
                ("v2", r2, "rcp-2026.05-v2"),
            ):
                recon = result["weight_reconciliation"]
                self.assertTrue(recon["micro_whole_buffer_match"], msg=label)
                self.assertTrue(recon["screening_books_consistent"], msg=label)
                self.assertTrue(recon["version_reset_closure_consistent"], msg=label)
                self.assertTrue(recon["weight_totals_consistent"], msg=(label, recon["notes"]))
                self.assertEqual(result["checkpoint"]["recipe_version"], version)
                self.assertEqual(result["checkpoint"]["active_count"], 4)
                self.assertEqual(result["checkpoint"]["total_weight"], 4.0)
            checkpoints = pipeline.list_checkpoints(limit=10)
            by_version = {item["recipe_version"]: item["revision"] for item in checkpoints}
            self.assertEqual(by_version["rcp-2026.04-v1"], 1)
            self.assertEqual(by_version["rcp-2026.05-v2"], 1)

            # Hot rule change to the boundary is honored by subsequent screening.
            updated = pipeline.update_safety_rules(
                {"sensor_blackout_min_missing": 3, "rule_revision": "rule-missing-v2"}
            )
            self.assertEqual(updated["sensor_blackout_min_missing"], 3)
            self.assertEqual(pipeline.safety_rule.rule_revision, "rule-missing-v2")
        finally:
            pipeline.close()

    def test_http_align_reports_blackout_evidence_and_reconciliation(self) -> None:
        tmpdir = tempfile.TemporaryDirectory()
        server = create_http_server(
            host="127.0.0.1", port=0, db_path=str(Path(tmpdir.name) / "http_missing.sqlite3")
        )
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            payload = {
                "idempotency_key": "http-missing-1",
                "shard_id": "http-missing-shard",
                "slice_size": 2,
                "charges": [
                    _charge_dict(51),
                    _charge_dict(52, bed_temp_c=None, sparger_dp_kpa=None,
                                 cl2_gauge_kpa=None, chlorine_vel_mps=None),
                    _charge_dict(53, furnace_id="CLF-02", bed_temp_c=None, prev_bed_temp_c=1085.0),
                ],
            }
            req = Request(
                f"http://127.0.0.1:{port}/chlorinator/charges/align",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=5.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 200)
            self.assertEqual(body["sparger_health"]["blackout_count"], 1)
            self.assertTrue(body["weight_reconciliation"]["weight_totals_consistent"])
            self.assertEqual(body["residuals"]["active_count"], 2)
            hot = next(d for d in body["sparger_health"]["decisions"]
                       if d["canonical_key"].endswith("|00000053"))
            self.assertEqual(hot["verdict"], "healthy")
            self.assertNotIn("thermocouple_spike", hot["reasons"])
        finally:
            server.shutdown()
            server.server_close()
            server.pipeline.close()
            thread.join(timeout=2.0)
            tmpdir.cleanup()


if __name__ == "__main__":
    unittest.main()
