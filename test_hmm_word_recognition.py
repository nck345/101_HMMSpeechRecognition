import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import librosa
from scipy.io import wavfile
from sklearn.preprocessing import StandardScaler

from hmm_word_recognition import (
    confusion_matrix,
    extract_features,
    load_audio,
    load_labels,
    make_left_right_model,
    save_model_artifacts,
    trim_word,
    word_index_from_filename,
)


class HMMWordRecognitionTests(unittest.TestCase):
    def test_labels_follow_numeric_filename_order(self):
        labels = load_labels()
        self.assertEqual(len(labels), 52)
        self.assertEqual(labels[0]["word"], "Chủ")
        self.assertEqual(labels[13]["word"], "Tới")
        self.assertEqual(labels[-1]["word"], "Thổ địa")
        self.assertEqual(word_index_from_filename("A01.wav"), 1)
        self.assertEqual(word_index_from_filename("T52.wav"), 52)

    def test_silence_trimming_keeps_word_interior_and_padding(self):
        sample_rate = 16000
        silence = np.zeros(int(0.25 * sample_rate))
        tone = 0.2 * np.sin(
            2 * np.pi * 220 * np.arange(int(0.18 * sample_rate)) / sample_rate
        )
        signal = np.concatenate((silence, tone, np.zeros(1200), tone, silence))
        segment = trim_word(signal, sample_rate)
        self.assertLess(segment["start_sample"], len(silence))
        self.assertGreater(segment["end_sample"], len(silence) + 2 * len(tone))
        self.assertGreater(segment["signal"].size, 2 * len(tone))

    def test_feature_extraction_returns_finite_39_dimensional_sequence(self):
        sample_rate = 16000
        silence = np.zeros(int(0.2 * sample_rate))
        time = np.arange(int(0.5 * sample_rate)) / sample_rate
        speech = 0.2 * np.sin(2 * np.pi * (180 + 200 * time) * time)
        audio = np.concatenate((silence, speech, silence))
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "A01.wav"
            wavfile.write(path, sample_rate, np.asarray(audio * 32767, dtype=np.int16))
            sequence, plot_pair = extract_features(path)
            decoded_rate, decoded_audio = load_audio(path)
            segment = trim_word(decoded_audio, decoded_rate)["signal"]
            expected_static = librosa.feature.mfcc(
                y=segment,
                sr=decoded_rate,
                n_mfcc=13,
                n_fft=512,
                win_length=400,
                hop_length=160,
                center=True,
            )
            expected_static -= np.mean(expected_static, axis=1, keepdims=True)
        self.assertEqual(sequence.ndim, 2)
        self.assertEqual(sequence.shape[1], 39)
        self.assertTrue(np.all(np.isfinite(sequence)))
        np.testing.assert_allclose(sequence[:, :13], expected_static.T, atol=1e-10)
        self.assertEqual(len(plot_pair), 2)

    def test_gmm_hmm_preserves_left_right_transition_topology(self):
        rng = np.random.default_rng(42)
        first = rng.normal(0.0, 0.5, size=(24, 39))
        second = rng.normal(0.2, 0.5, size=(24, 39))
        model = make_left_right_model(3, 1, random_state=42, n_iter=3)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            model.fit(np.concatenate((first, second)), lengths=[len(first), len(second)])
        self.assertEqual(model.startprob_[0], 1.0)
        self.assertTrue(np.allclose(model.startprob_[1:], 0.0))
        self.assertEqual(model.transmat_[0, 2], 0.0)
        self.assertEqual(model.transmat_[1, 0], 0.0)
        self.assertTrue(np.all(np.isfinite(model.transmat_)))
        self.assertTrue(np.allclose(model.transmat_.sum(axis=1), 1.0))
        self.assertTrue(np.all(np.isfinite(model.covars_)))
        self.assertTrue(np.all(model.covars_ > 0.0))
        _, states = model.decode(first, algorithm="viterbi")
        self.assertEqual(states[0], 0)
        self.assertTrue(np.all(np.diff(states) >= 0))

    def test_confusion_matrix_counts_word_pairs(self):
        labels = load_labels()
        matrix = confusion_matrix(
            ["VC001", "VC001", "VC002"],
            ["VC001", "VC002", "VC002"],
            labels,
        )
        self.assertEqual(matrix[0, 0], 1)
        self.assertEqual(matrix[0, 1], 1)
        self.assertEqual(matrix[1, 1], 1)
        self.assertEqual(int(matrix.sum()), 3)

    def test_saves_one_pickled_model_per_word_and_shared_scaler(self):
        labels = load_labels()
        rng = np.random.default_rng(42)
        first = rng.normal(0.0, 0.5, size=(24, 39))
        second = rng.normal(0.2, 0.5, size=(24, 39))
        model = make_left_right_model(3, 1, random_state=42, n_iter=3)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            model.fit(np.concatenate((first, second)), lengths=[len(first), len(second)])
        scaler = StandardScaler().fit(np.concatenate((first, second)))
        models = {label["word_id"]: model for label in labels}

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            save_model_artifacts(
                models,
                scaler,
                labels,
                {"n_states": 3, "n_mixes": 1},
                output_dir,
            )
            model_dir = output_dir / "models"
            saved_models = list(model_dir.glob("VC*.pkl"))
            self.assertEqual(len(saved_models), 52)
            with (model_dir / "VC001.pkl").open("rb") as file:
                restored = pickle.load(file)
            self.assertEqual(restored.n_components, 3)
            with (model_dir / "scaler.pkl").open("rb") as file:
                restored_scaler = pickle.load(file)
            self.assertEqual(restored_scaler.mean_.shape, (39,))
            manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["model_count"], 52)
            self.assertEqual(
                manifest["feature_definition"],
                "13 MFCC coefficients C0-C12 + delta + delta-delta",
            )


if __name__ == "__main__":
    unittest.main()
