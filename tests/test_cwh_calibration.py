import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from cold_to_warm.cwh_v4.calibration import linear_owners
from cold_to_warm.cwh_v4.policy import read_policy
from cold_to_warm.tools.fit_combined_policy import aligned_groups, prepare, replay_batch


class CalibrationTests(unittest.TestCase):
    def test_repeat_runs_control_capture_then_one_fresh_treatment(self):
        script = Path(__file__).resolve().parents[1] / "cold_to_warm/run_calibrated_cwh.sh"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env_file = root / "env.sh"
            env_file.write_text('export PROJ="$CWH_PROJECT_ROOT"\n')
            harness = root / "harness.sh"
            harness.write_text("""
python() {
    if [ "$2" = fit ]; then printf '{}\\n' > "$4"; fi
    if [ "$1" = -c ]; then printf 'fixture-policy-sha\\n'; fi
}
bash() {
    printf '%s|%s|%s|%s|%s|%s\\n' "$2" "${MOE_CWH_POLICY:-}" \
        "${MOE_CWH_CAPTURE_DIR:-}" "${MOE_GED_GAMMA:-}" "$MOE_CWH_EXPERIMENT" \
        "${CWH_POLICY_SHA256:-}" >> "$TEST_LOG"
}
""")
            log = root / "events"
            env = dict(os.environ, CWH_ENV_FILE=str(env_file), BASH_ENV=str(harness),
                       TEST_LOG=str(log), SLURM_JOB_NUM_NODES="4", ATTN_TP="1",
                       MOE_GED_GAMMA="1.5", CWH_RESULTS_ROOT=str(root / "results"),
                       MOE_CWH_POLICY="stale.json")
            for variant in ("combined_g1.5", "native_cwh", "kernel_cwh"):
                subprocess.run(["/bin/bash", str(script), variant, "2"],
                               env=env, check=True, capture_output=True, text=True)
            calls = [line.split("|") for line in log.read_text().splitlines()]
            self.assertEqual([row[0] for row in calls], ["cwh-calibration", "time"] * 6)
            self.assertEqual([row[3] for row in calls], ["1.5"] * 4 + [""] * 8)
            self.assertEqual({row[4] for row in calls}, {"1"})
            for capture, treatment in zip(calls[::2], calls[1::2]):
                self.assertFalse(capture[1])
                self.assertTrue(capture[2].endswith("/calibration/capture"))
                self.assertTrue(treatment[1].endswith("/policy.json"))
                self.assertFalse(treatment[2])
                self.assertFalse(capture[5])
                self.assertEqual(treatment[5], "fixture-policy-sha")
            self.assertEqual(len({row[1] for row in calls[1::2]}), 6)

    def test_existing_sweep_keeps_teammate_entrypoints_and_flags(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("slurm", "bench", "cold_to_warm"):
                (root / name).mkdir()
            entry = root / "slurm/combined_sweep.sbatch"
            entry.write_text((repo / "slurm/combined_sweep.sbatch").read_text().replace(
                "PROJ=/pscratch/sd/x/xuanyu/moe_imbalance", f'PROJ="{root}"'))
            programs = {
                "slurm/compile_cache.sh": 'printf "cache|%s\\n" "$1" >> "$TEST_LOG"',
                "bench/run_e2e.sh": 'printf "team|%s|%s|%s|%s|%s|%s\\n" '
                                    '"${RESULTS_ROOT##*/}" "${MOE_EP_LOCAL_ACTIVATION:-}" '
                                    '"${MOE_GED_GAMMA:-}" "${MOE_CWH_EXPERIMENT:-}" '
                                    '"$QUALITY" "$*" >> "$TEST_LOG"',
                "cold_to_warm/run_calibrated_cwh.sh": 'printf "cwh|%s|%s|%s|%s|%s\\n" '
                                                      '"$1" "${MOE_EP_LOCAL_ACTIVATION:-}" '
                                                      '"${MOE_GED_GAMMA:-}" "$QUALITY" "$2" >> "$TEST_LOG"',
            }
            for name, body in programs.items():
                script = root / name
                script.write_text("#!/bin/bash\n" + body + "\n")
                script.chmod(0o755)
            log = root / "events"
            env = dict(os.environ, REPS="2", QUALITY="0", TEST_LOG=str(log), VARIANTS=(
                "vllm native_cwh kernel kernel_cwh kernel_ged_g1.5 combined_g1.5"
            ))
            subprocess.run(["/bin/bash", entry], env=env, check=True, capture_output=True)
            self.assertEqual(log.read_text().splitlines(), [
                "cache|restore",
                "team|vllm||||1|natural time 2",
                "cwh|native_cwh|||0|2",
                "team|kernel|1|||1|natural time 2",
                "cwh|kernel_cwh|1||0|2",
                "team|kernel_ged_g1.5|1|1.5||1|natural time 2",
                "cwh|combined_g1.5|1|1.5|0|2",
                "cache|save",
            ])
            log.unlink()
            subprocess.run(["/bin/bash", entry], env={**env, "VARIANTS": "kernel_cwh"},
                           check=True, capture_output=True)
            self.assertEqual(log.read_text().splitlines(), ["cwh|kernel_cwh|1||0|2"])

    def test_timed_prompt_prefix_is_excluded_from_both_calibration_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "input.jsonl"
            path.write_text("".join(json.dumps({"prompt": p}) + "\n"
                                    for p in ("a", "b", "b", "c", "d", "e", "f")))
            prepare(path, root, timed=2, calibration=2, seed=1)
            train, holdout = ({json.loads(row)["prompt"] for row in
                               (root / f"{split}.jsonl").read_text().splitlines()}
                              for split in ("train", "holdout"))
            self.assertEqual(train | holdout, {"c", "d", "e", "f"})
            self.assertFalse(train & holdout)

    def test_ep16_allows_replica_within_an_old_ep4_shard(self):
        self.assertEqual(linear_owners(4)[6], linear_owners(4)[10])
        self.assertNotEqual(linear_owners(16)[6], linear_owners(16)[10])
        with tempfile.TemporaryDirectory() as directory:
            policy = Path(directory) / "policy.json"
            layers = [{"layer": layer, "enabled": False} for layer in range(48)]
            layers[0].update(enabled=True, cold=6, warm=11, hot=10, replica_fraction=.5)
            policy.write_text(json.dumps({"layers": layers}))
            with self.assertRaisesRegex(ValueError, "different GPU"):
                read_policy(policy)
            policy.write_text(json.dumps({"layers": layers, "target_ep_size": 16}))
            self.assertEqual(read_policy(policy)[0]["target_ep_size"], 16)

    def test_alignment_checks_dp_signatures_and_retains_padding_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = np.zeros((3, 145), dtype=np.float32)
            rows[:, 128:136] = np.arange(8)
            rows[:, 136:144] = .125
            rows[:2, -1] = 1
            for rank in range(4):
                rank_dir = root / f"rank{rank}"
                rank_dir.mkdir()
                with (rank_dir / "train_00.npyseq").open("wb") as stream:
                    for call in (0, 8):
                        np.save(stream, [call, 3, 3, 3, 3])
                        np.save(stream, rows)
            captures = aligned_groups(root, 4, "train", 0)
            self.assertEqual(len(captures), 2)
            self.assertEqual(captures[0][0].ids.shape, (2, 8))
            self.assertEqual(captures[0][0].payload[0].shape, (3, 128))
            rule = dict(layer=0, cold=0, warm=19, hot=1, replica_fraction=1)
            stock = replay_batch(captures[0][0], None, None, 0.0625)
            mapped = replay_batch(captures[0][0], rule, None, 0.0625)
            np.testing.assert_array_equal(stock[0], list(range(8)))
            np.testing.assert_array_equal(mapped[0], [19, 0, 2, 3, 4, 5, 6, 7])
            f = root / "rank1" / "train_00.npyseq"
            with f.open("wb") as stream:
                np.save(stream, [0, 4, 3, 3, 3])
                np.save(stream, rows)
            with self.assertRaisesRegex(ValueError, "Unsynchronized"):
                aligned_groups(root, 4, "train", 0)


if __name__ == "__main__":
    unittest.main()
