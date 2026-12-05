import unittest
from types import SimpleNamespace

import numpy as np
import torch

from vllm_global_drop import readout


class ReadoutRows(unittest.TestCase):
    def test_reordered_ragged_completed_discarded_and_decode(self):
        class FakeRunner:
            def _prepare_inputs(self, step):
                # Include the last scheduled token for *every* request, just as
                # the upstream runner does, including discarded partial-prefill tails.
                schedule = np.asarray(step.schedule, dtype=np.int32)
                logits = torch.from_numpy(np.cumsum(schedule, dtype=np.int32)-1)
                self.input_batch = SimpleNamespace(num_reqs=len(schedule),
                    num_prompt_tokens=np.asarray(step.prompt),
                    num_computed_tokens_cpu=np.asarray(step.computed))
                return {}, logits, None, schedule, None, int(schedule.max()), None, None

            def execute_model(self, step):
                self._prepare_inputs(step)
                return readout.prompt_final_rows(step.total_num_scheduled_tokens, torch.device("cpu"))

        readout.reset_capture_stats()
        runner = FakeRunner()
        readout._wrap_runner(FakeRunner)
        readout._wrap_runner(FakeRunner)
        # Row 0 is a partial prompt, row 1 completes and row 2 is an incremental decode.
        def step(prompts, computed, scheduled):
            return SimpleNamespace(prompt=prompts, computed=computed, schedule=scheduled,
                                   total_num_scheduled_tokens=sum(scheduled))
        self.assertEqual(runner.execute_model(step([9,6,2],[0,4,2],[4,2,1])).tolist(), [5])
        # A new order in a different step. The former partial prompt now finishes.
        self.assertEqual(runner.execute_model(step([2,9],[0,4],[2,5])).tolist(), [1,6])
        self.assertEqual(runner.execute_model(step([9],[1],[2])).tolist(), [])
        self.assertEqual(readout.capture_stats(), {"scheduled_steps":3,"prompt_final_rows":3})
        self.assertEqual(readout.prompt_final_rows(20, "cpu").tolist(), [])

    def test_scope_cleanup_after_failure(self):
        class FailingRunner:
            def _prepare_inputs(self, step):
                raise AssertionError("should not be called")

            def execute_model(self, step):
                return readout.prompt_final_rows(2, "cpu")
        readout._wrap_runner(FailingRunner)
        with self.assertRaisesRegex(RuntimeError,"before capturing"):
            FailingRunner().execute_model(None)
        self.assertEqual(readout.prompt_final_rows(2, "cpu").tolist(), [])
