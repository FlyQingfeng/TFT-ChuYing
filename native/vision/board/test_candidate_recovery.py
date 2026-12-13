import hashlib
import io
import os
from contextlib import ExitStack, redirect_stderr
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


MODULE_PATH = Path(__file__).with_name('candidate_recovery.py')
SPEC = importlib.util.spec_from_file_location('candidate_recovery_under_test', MODULE_PATH)
candidate_recovery = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = candidate_recovery
SPEC.loader.exec_module(candidate_recovery)


def prediction(key, score, second_key='other', second_score=0.1):
    return [
        {'key': key, 'score': score},
        {'key': second_key, 'score': second_score},
    ]


class CandidateRecoveryTests(unittest.TestCase):
    def test_check_pair_accepts_matching_files_and_rejects_mismatch(self):
        files = {'heroes.onnx': b'model', 'heroes.labels.json': b'labels'}
        pair = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for name, data in files.items():
                (path / name).write_bytes(data)
            with patch.object(candidate_recovery, 'PAIR', pair):
                candidate_recovery.check_pair(path)
                (path / 'heroes.onnx').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'Uncalibrated recovery model'):
                    candidate_recovery.check_pair(path)

    def test_view_boxes_returns_three_clipped_boxes(self):
        boxes = candidate_recovery.view_boxes((10, 20, 110, 120), 100, 100)
        self.assertEqual(len(boxes), 3)
        for left, top, right, bottom in boxes:
            self.assertGreaterEqual(left, 0)
            self.assertGreaterEqual(top, 0)
            self.assertLessEqual(right, 100)
            self.assertLessEqual(bottom, 100)
            self.assertLess(left, right)
            self.assertLess(top, bottom)

    def test_proposal_score_interval(self):
        for score, allowed in ((.1499, False), (.15, True), (.3499, True), (.35, False)):
            with self.subTest(score=score):
                box = {'slot': 'R1_C1', 'score': score}
                got = list(candidate_recovery.proposals([box], [], {'R1_C1': {'status': 'unknown'}}))
                self.assertEqual(got, [dict(box, source='lowScoreRecovery')] if allowed else [])
                self.assertNotIn('source', box)

    def test_proposal_guards_independently(self):
        box = {'slot': 'R1_C1', 'score': .2}
        cell = {'status': 'unknown'}
        for reason, raw, taken, cells in [
            ('existing', [box], [box], {'R1_C1': cell}),
            ('duplicate', [box, dict(box)], [], {'R1_C1': cell}),
            ('no slot', [{'score': .2}], [], {None: cell}),
            ('absent cell', [box], [], {}),
            ('bar', [box], [], {'R1_C1': dict(cell, healthBar=True)}),
            ('forge', [box], [], {'R1_C1': dict(cell, forge=True)}),
            ('occupied', [box], [], {'R1_C1': {'status': 'occupied'}}),
            ('empty', [box], [], {'R1_C1': {'status': 'empty'}}),
        ]:
            with self.subTest(reason=reason):
                self.assertEqual(list(candidate_recovery.proposals(raw, taken, cells)), [])

    def test_eligible_defaults_missing_source_to_detector(self):
        cells = {'R1_C1': {'status': 'occupied'}}
        base = {'slot': 'R1_C1', 'uncertain': True, 'score': 0.35}
        self.assertTrue(candidate_recovery.eligible(base, cells, {'R1_C1': 1}))
        for override in ({'uncertain': False}, {'source': 'lowScoreRecovery'}, {'forge': True}):
            with self.subTest(override=override):
                self.assertFalse(candidate_recovery.eligible(dict(base, **override), cells, {'R1_C1': 1}))
        self.assertFalse(candidate_recovery.eligible(
            {**base, 'source': 'healthBar'}, cells, {'R1_C1': 1}))
        self.assertFalse(candidate_recovery.eligible(
            {**base, 'score': 0.3499}, cells, {'R1_C1': 1}))
        self.assertFalse(candidate_recovery.eligible(
            base, cells, {'R1_C1': 2}))
        self.assertFalse(candidate_recovery.eligible(
            base, {'R1_C1': {'status': 'unknown'}}, {'R1_C1': 1}))
        self.assertFalse(candidate_recovery.eligible(
            base, {'R1_C1': {'status': 'occupied', 'forge': True}}, {'R1_C1': 1}))

    def test_confident_and_health_bar_require_occupied_non_forge_cell(self):
        ranked = prediction('hero', 0.9, second_score=0.49)
        self.assertTrue(candidate_recovery.confident(ranked))
        self.assertFalse(candidate_recovery.confident(prediction('hero', 0.8999, second_score=0.1)))
        self.assertFalse(candidate_recovery.confident(prediction('hero', 0.95, second_score=0.56)))
        cell = {'status': 'occupied', 'healthBar': True}
        self.assertTrue(candidate_recovery.accept_bar(cell, ranked))
        self.assertFalse(candidate_recovery.accept_bar({**cell, 'forge': True}, ranked))
        self.assertFalse(candidate_recovery.accept_bar({**cell, 'status': 'unknown'}, ranked))
        self.assertFalse(candidate_recovery.accept_bar({**cell, 'healthBar': False}, ranked))

    def test_multiview_accepts_only_stable_same_prediction(self):
        base = prediction('hero', 0.6, second_score=0.1)
        stable = [prediction('hero', 0.6, second_score=0.1) for _ in range(3)]
        self.assertTrue(candidate_recovery.accept_multiview(base, stable))
        self.assertFalse(candidate_recovery.accept_multiview(base, stable[:2]))
        self.assertFalse(candidate_recovery.accept_multiview(
            base, [prediction('other', 0.6, second_score=0.1), *stable[1:]]))
        self.assertFalse(candidate_recovery.accept_multiview(
            base, [prediction('hero', 0.4499, second_score=0.1), *stable[1:]]))
        self.assertFalse(candidate_recovery.accept_multiview(
            base, [prediction('hero', 0.6, second_score=0.31), *stable[1:]]))
        self.assertFalse(candidate_recovery.accept_multiview([], stable))


class GateBoundaryTests(unittest.TestCase):
    def test_zoom_requires_unique_same_slot_nonforge(self):
        proposal = dict(slot='R2_C2', xyxy=[0, 0, 100, 100])
        match = dict(proposal, score=.42, xyxy=[5, 5, 95, 95])
        other = dict(match, slot='R2_C1')
        zoom = candidate_recovery.zoom_match
        self.assertEqual(zoom(proposal, [other, match], .9), .42)
        for candidates in ([], [other], [match, match], [dict(match, forge=True)]):
            with self.subTest(candidates=candidates):
                self.assertEqual(zoom(proposal, candidates, .9), 0)

    def test_zoom_iou_and_invalid_boxes(self):
        proposal = dict(slot='x', xyxy=[0, 0, 100, 100])
        for box, expected in (([5, 5, 50, 95], .32), ([5, 5, 49, 95], 0),
                              ([20, 0, 20, 100], 0), ([120, 0, 220, 100], 0)):
            with self.subTest(box=box):
                match = dict(slot='x', score=.32, xyxy=box)
                self.assertEqual(candidate_recovery.zoom_match(proposal, [match], .9), expected)
        invalid = dict(proposal, xyxy=[1, 0, 0, 10])
        self.assertEqual(candidate_recovery.zoom_match(invalid, [match], 1.15), 0)

    def test_occupancy_requires_two_checks_and_in_range_proposal(self):
        for score, checks, expected in ((.15, [.15, .15], True), (.3499, [0, .35], True),
                                        (.15, [.1499, .3499], False), (.35, [.8, .8], False),
                                        (.1499, [.7, .7], False), (.2, [], False),
                                        (.2, [.35], False), (.2, [.4] * 3, False)):
            with self.subTest(score=score, checks=checks):
                self.assertEqual(candidate_recovery.confirm_occupancy({'score': score}, checks), expected)

    def test_bar_view_requires_unique_occupied_bar(self):
        d = dict(slot='x', source='healthBar', uncertain=True)
        cell = dict(status='occupied', healthBar=True)
        check = candidate_recovery.check_bar_view
        self.assertTrue(check(d, {'x': cell}, {'x': 1}))
        for det, state, n in (({}, {}, 2), ({}, {}, 0), ({'slot': 'y'}, {}, 1),
                              ({'source': 'detector'}, {}, 1), ({'uncertain': False}, {}, 1),
                              ({'forge': True}, {}, 1), ({}, {'forge': True}, 1),
                              ({}, {'healthBar': False}, 1), ({}, {'status': 'unknown'}, 1)):
            with self.subTest(det=det, state=state, n=n):
                self.assertFalse(check({**d, **det}, {'x': {**cell, **state}}, {'x': n}))

    def test_corroboration_requires_agreement_and_two_scores_in_every_view(self):
        check = candidate_recovery.corroborated
        pair = prediction('a', .375, second_score=.125)
        self.assertTrue(check(pair, [pair] * 3))
        for bad in ([], pair[:1], prediction('b', .8), prediction('a', .374, second_score=.125),
                    prediction('a', 0, second_score=0)):
            with self.subTest(bad=bad):
                self.assertFalse(check(pair, [pair, bad, pair]))
                self.assertFalse(check(bad, [pair] * 3))
        self.assertFalse(check(pair, [pair] * 2))

    def test_corroboration_mean_includes_base(self):
        pair = prediction('a', .2, second_score=.05)
        self.assertTrue(candidate_recovery.corroborated(pair, [pair] * 3))
        weak = prediction('a', .199, second_score=.05)
        self.assertFalse(candidate_recovery.corroborated(weak, [pair] * 3))


class PipelineGuardTests(unittest.TestCase):
    def setUp(self):
        import test_frame as client
        import candidate_recovery as policy
        self.client = client
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, {}, clear=True))
        for name in ('NativeClient', 'Classifier', 'StarModel', 'ForgeMatcher'):
            stack.enter_context(patch.object(client, name))
        self.verify = stack.enter_context(patch.object(policy, 'check_pair'))
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        (self.root / 'heroes.onnx').touch()
        self.pilot = self.root / 'board-pilot.exe'

    def test_default_and_multiview_alone_are_off(self):
        for config in ({}, {'TFT_S19_MULTIVIEW': '1'}):
            with self.subTest(config=config), patch.dict(os.environ, config):
                pipe = self.client.Pipeline(self.pilot, None)
                self.assertIsNone(pipe.recovery)
                self.assertFalse(pipe.multiview)
                pipe.close()
        self.verify.assert_not_called()

    def test_recovery_requires_pilot_candidate_and_nonbaseline(self):
        os.environ['TFT_S19_RECOVERY'] = '1'
        for pilot, model, baseline in ((None, str(self.root), '0'), (self.pilot, '', '0'),
                                        (self.pilot, str(self.root), '1')):
            with self.subTest(pilot=pilot, model=model, baseline=baseline):
                os.environ.update(TFT_REVIEW_MODEL=model, TFT_BASELINE=baseline)
                with self.assertRaisesRegex(ValueError, 'requires board-pilot'):
                    self.client.Pipeline(pilot, None)
        self.verify.assert_not_called()
        self.client.NativeClient.assert_not_called()

    def test_unverified_pair_stops_before_startup(self):
        os.environ.update(TFT_S19_RECOVERY='1', TFT_REVIEW_MODEL=str(self.root))
        self.verify.side_effect = ValueError('bad pair')
        with self.assertRaisesRegex(ValueError, 'bad pair'):
            self.client.Pipeline(self.pilot, self.root / 'full.exe')
        self.verify.assert_called_once_with(self.root)
        self.client.Classifier.assert_not_called()
        self.client.NativeClient.assert_not_called()

    def test_threshold_limits_secondary_detection_and_multiview(self):
        c = self.client
        os.environ.update(TFT_S19_RECOVERY='1', TFT_S19_MULTIVIEW='1', TFT_REVIEW_MODEL=str(self.root))
        pipe = c.Pipeline(self.pilot, None)
        self.addCleanup(pipe.close)
        self.verify.assert_called_once_with(self.root)
        self.assertTrue(pipe.multiview)
        pipe.forges = None
        img = self.root / 'frame.png'
        c.Image.new('RGB', (1280, 720)).save(img)
        state = {'boardDetections': [{'slot': 'R1_C1', 'score': .8, 'xyxy': [10, 20, 70, 110]}],
                 'board': {'R1_C1': {'status': 'occupied'}}}
        with patch.object(c, 'run_full_state', return_value=(state, None)), \
             patch.object(c, 'run_occupancy', return_value={}) as detect, \
             patch.object(c.board_review, 'current', return_value={}), \
             patch.object(c, 'annotate', side_effect=lambda source, *_: source):
            for threshold, enabled in ((.34, False), (.35, True), (.36, False)):
                with self.subTest(threshold=threshold):
                    detect.reset_mock()
                    pipe.hero_classifier.topk.side_effect = [prediction('hero', .58)] * 4
                    result = pipe.analyze(img, self.root / 'out.jpg', threshold, 2)
                    d = result['detections'][0]
                    self.assertEqual(d['uncertain'], not enabled)
                    self.assertEqual(d.get('multiViewAccepted', False), enabled)
                    if enabled:
                        detect.assert_called_once_with(pipe.occupancy, img, .15)
                    else:
                        detect.assert_not_called()

    def test_multiview_cli_requires_recovery(self):
        import evaluate_generalization_pipeline as replay
        err = io.StringIO()
        args = ['replay', '--multiview', '--run', '.', '--game', '.', '--out', '.']
        with patch.object(sys, 'argv', args), redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            replay.main()
        self.assertEqual(cm.exception.code, 2)
        self.assertIn('--multiview requires --recovery', err.getvalue())


if __name__ == '__main__':
    unittest.main()
