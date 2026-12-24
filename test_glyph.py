"""Consolidated verification suite for Glyph (core engine, FiLM math, profiles & demo)."""
from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

from glyph_core import (
    ALPHABET,
    CHAR_ALPHABET,
    CHAR_INDEX,
    CRNN,
    CRNNv2,
    CharNet,
    CharRecognizer,
    DEFAULT_RULE,
    GlyphEngine,
    Rule,
    STRIDE,
    batch_images,
    bn_channels,
    bucket_width,
    char_logits_with_code,
    char_strip,
    code_size,
    conditioned,
    ctc_loss,
    ctc_prefix_beam_decode,
    ctc_rescore_ensemble,
    decode,
    edits,
    encode_text,
    extract_evidence,
    load_char_checkpoint,
    load_checkpoint,
    min_ctc_steps,
    preflight_report,
    save_char_checkpoint,
    strip,
    torch,
    trim_margin,
    valid_text,
)


def _synthetic_word_image(text: str = "Hi", pad: int = 20) -> Image.Image:
    im = Image.new("L", (240 + 2 * pad, 80 + 2 * pad), 255)
    d = ImageDraw.Draw(im)
    d.line([(pad + 20, pad + 65), (pad + 35, pad + 15)], fill=10, width=6)
    d.line([(pad + 70, pad + 65), (pad + 85, pad + 15)], fill=10, width=6)
    d.line([(pad + 28, pad + 40), (pad + 78, pad + 40)], fill=10, width=5)
    d.ellipse([(pad + 115, pad + 28), (pad + 155, pad + 68)], outline=10, width=6)
    return im


def _data_url(im: Image.Image) -> str:
    buf = BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class CoreTests(unittest.TestCase):
    def test_preflight_passes(self):
        rep = preflight_report()
        self.assertEqual(rep["failed_required"], [])

    def test_preprocess_and_trim(self):
        padded = _synthetic_word_image(pad=45)
        trimmed = trim_margin(padded)
        self.assertLess(trimmed.width, padded.width)
        arr = strip(trimmed)
        self.assertEqual(arr.shape[0], 32)
        self.assertEqual(arr.shape[1] % STRIDE, 0)
        self.assertEqual(arr.dtype, np.uint8)
        self.assertTrue(arr.any())
        self.assertEqual(bucket_width(arr.shape[1]) % 16, 0)

    def test_ctc_decode_steps_and_edits(self):
        a = ALPHABET.index("a") + 1
        o = ALPHABET.index("o") + 1
        self.assertEqual(decode([o, o, 0, o, o]), "oo")
        self.assertEqual(decode([o, o, o]), "o")
        self.assertEqual(decode([0, a, a, 0, a]), "aa")
        self.assertEqual(min_ctc_steps("book"), 5)
        self.assertTrue(valid_text("Hello!"))
        self.assertFalse(valid_text("..."))
        self.assertEqual(edits("cat", "cot"), (1, 0, 0))
        self.assertEqual(edits("cat", "cats"), (0, 1, 0))
        self.assertEqual(edits("cats", "cat"), (0, 0, 1))

    def test_beam_and_rescore_on_synthetic_logits(self):
        z = torch.full((6, len(ALPHABET) + 1), -5.0)
        c_idx = ALPHABET.index("c") + 1
        a_idx = ALPHABET.index("a") + 1
        t_idx = ALPHABET.index("t") + 1
        for t, idx in enumerate([c_idx, c_idx, 0, a_idx, t_idx, t_idx]):
            z[t, idx] = 5.0
        self.assertEqual(ctc_prefix_beam_decode(z, beam_size=4), "cat")
        self.assertEqual(ctc_rescore_ensemble([z, z]), "cat")

    def test_film_identity_and_finite_difference_gradient(self):
        torch.manual_seed(7)
        for cls in (CRNN, CRNNv2):
            model = cls().eval().requires_grad_(False)
            arr = strip(_synthetic_word_image())
            x = torch.from_numpy(batch_images([arr])).float() / 255.0
            zero = torch.zeros(1, code_size(model))
            z_base, h_base, v_base = model(x, features=True)
            z_film, h_film, v_film = conditioned(model, x, zero)
            self.assertLess(float((z_base - z_film).abs().max()), 1e-6)
            self.assertLess(float((h_base - h_film).abs().max()), 1e-6)
            self.assertLess(float((v_base - v_film).abs().max()), 1e-6)

            # Verify extract_evidence negative gradient matches central finite differences in float64.
            # Add tiny jitter to avoid non-differentiable exact-zero ties inside MaxPool2d.
            m64 = cls().double().eval().requires_grad_(False)
            x64 = x.double() + 1e-3 * torch.randn_like(x, dtype=torch.float64)
            ev64 = extract_evidence(m64, x64, [arr.shape[1]], ["Hi"], temperature=2.0, memory=True)[0]
            self.assertIsNotNone(ev64.key)
            self.assertIsNotNone(ev64.residual)
            tgt = torch.tensor(encode_text("Hi"), dtype=torch.long)
            lengths = torch.tensor([arr.shape[1] // STRIDE], dtype=torch.long)
            tlens = torch.tensor([2], dtype=torch.long)
            eps = 1e-5
            # Evaluate finite differences on the exact same width-bucketed float64 tensor.
            for coord in (0, 17, 100, code_size(m64) - 1):
                c_pos = torch.zeros(1, code_size(m64), dtype=torch.float64)
                c_neg = torch.zeros(1, code_size(m64), dtype=torch.float64)
                c_pos[0, coord] = eps
                c_neg[0, coord] = -eps
                with torch.no_grad():
                    zp = conditioned(m64, x64, c_pos)[0][:, : int(lengths[0])]
                    zn = conditioned(m64, x64, c_neg)[0][:, : int(lengths[0])]
                    lp = ctc_loss(zp / 2.0, tgt, lengths, tlens, reduction="sum")
                    ln = ctc_loss(zn / 2.0, tgt, lengths, tlens, reduction="sum")
                fd = -float((lp - ln) / (2 * eps))
                self.assertAlmostEqual(float(ev64.direction[coord]), fd, delta=max(1e-5, 1e-3 * abs(fd)))

    def test_profile_crud_isolation_and_exact_unlearning(self):
        torch.manual_seed(11)
        model = CRNN().eval().requires_grad_(False)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "m.pt"
            torch.save(
                dict(
                    format="glyph-word-1",
                    alphabet=ALPHABET,
                    model_config=dict(hidden=128, dropout=0.2, sequence="lstm", depth=2),
                    weights=model.state_dict(),
                ),
                ckpt,
            )
            rule = Rule(method="gradient", scale=0.05, shrink=2.0, local=5.0, minimum=1)
            eng = GlyphEngine.load(ckpt, profile_dir=Path(tmp) / "profiles", rule=rule, device="cpu")
            p1 = eng.create_profile("user_a", persistent=True)
            p2 = eng.create_profile("user_b", persistent=True)
            im1 = _synthetic_word_image(pad=10)
            im2 = _synthetic_word_image(pad=30)
            arr1, arr2 = strip(im1), strip(im2)

            base_z = eng.recognizer.score([arr2], None)[0]
            k1 = eng.learn_strip(p1, arr1, "Hi")
            k2 = eng.learn_strip(p1, arr2, "Ho")
            # Duplicate image with same label is a no-op; different label raises.
            self.assertEqual(eng.learn_strip(p1, arr1, "Hi"), k1)
            with self.assertRaises(ValueError):
                eng.learn_strip(p1, arr1, "No")
            # User isolation: p2 stays identical to base model.
            self.assertLess(float((eng.recognizer.score([arr2], [p2._state])[0] - base_z).abs().max()), 1e-6)
            # Persistence reload parity.
            fresh = GlyphEngine.load(ckpt, profile_dir=Path(tmp) / "profiles", rule=rule, device="cpu")
            reloaded = fresh.load_profile("user_a")
            self.assertLess(
                float((eng.recognizer.score([arr2], [p1._state])[0] - fresh.recognizer.score([arr2], [reloaded._state])[0]).abs().max()),
                1e-6,
            )
            # Exact unlearning on remove.
            eng.learn_strip(p2, arr1, "Hi")
            eng.remove(p1, k2)
            diff = float((eng.recognizer.score([arr2], [p1._state])[0] - eng.recognizer.score([arr2], [p2._state])[0]).abs().max())
            self.assertLess(diff, 1e-6)
            # Correction, reset, delete & stale-handle guard.
            eng.correct(p1, k1, "Ho")
            eng.reset(p1)
            self.assertEqual(eng.statistics(p1)["examples"], 0)
            eng.delete_profile(p1)
            with self.assertRaises(RuntimeError):
                fresh.predict_strip(arr2, reloaded)


class RealCheckpointAndDemoTests(unittest.TestCase):
    def test_real_checkpoints_and_demo_backend(self):
        from glyph_core import discover_models

        models = discover_models()
        if not models:
            self.skipTest("No trained .pt checkpoints in artifacts/")
        # Verify every discovered checkpoint loads cleanly.
        for name, (_, path) in models.items():
            m, _ = load_checkpoint(path, "cpu")
            self.assertGreater(sum(p.numel() for p in m.parameters()), 1_000_000)

        from demo import DemoState

        demo = DemoState(device="cpu", persistent=False)
        res = demo.predict(dict(image=_data_url(_synthetic_word_image()), trim_margin=True))
        self.assertIn("base_text", res)
        self.assertGreater(len(res["slices"]), 0)
        self.assertFalse(res["profile"]["active"])

        if demo.corpus is not None:
            w = demo.writer_list[0]["id"]
            ids = []
            for pos in range(5):
                s = demo.sample(w, pos)
                ids.append(demo.confirm(dict(sample_idx=s["sample_idx"], text=s["truth"]))["id"])
            self.assertTrue(demo.profile_info()["active"])
            self.assertGreater(demo.profile_info()["film_norm"], 0.0)
            # Switch across every available model while preserving & rebuilding profile.
            for mname in models:
                info = demo.set_model(mname)
                self.assertEqual(info["model"], mname)
                self.assertTrue(info["active"])
            # Delete 5th word -> drops below safeguard -> exact unlearning back to 0.0 FiLM norm.
            demo.remove(dict(id=ids[-1]))
            self.assertFalse(demo.profile_info()["active"])
            self.assertEqual(demo.profile_info()["film_norm"], 0.0)
            demo.reset()
            self.assertEqual(demo.profile_info()["count"], 0)

    def test_fresh_clone_zero_artifact_demo_and_train_cli(self):
        """Verify a fresh clone (empty artifacts/ and data/) boots demo.py and trains a checkpoint."""
        import csv
        from demo import DemoState
        from glyph_core import strip, train_corpus

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            # 1. Demo boots cleanly with zero weights & zero corpus.
            demo = DemoState(device="cpu", root=tmp_root)
            self.assertTrue(demo.untrained)
            self.assertIsNone(demo.corpus)
            img = _data_url(_synthetic_word_image())
            pred = demo.predict(dict(image=img, trim_margin=True))
            self.assertTrue(pred["profile"]["untrained"])
            self.assertGreater(len(pred["slices"]), 0)
            # Confirm 5 synthetic strips -> activates FiLM, survives restart, & exact removal persists.
            ids = []
            for i in range(5):
                b = Image.new("L", (160 + i * 12, 48), 255)
                ImageDraw.Draw(b).text((12, 14), f"hi{i}", fill=0)
                ids.append(demo.confirm(dict(image=_data_url(b), text=f"hi{i}", trim_margin=True))["id"])
            info_before = demo.profile_info()
            self.assertTrue(info_before["active"])
            self.assertTrue(info_before["persistent"])
            # Simulated server restart reloads exact same persisted profile from profiles/demo/.
            restarted = DemoState(device="cpu", root=tmp_root)
            info_after = restarted.profile_info()
            self.assertEqual(info_after["count"], 5)
            self.assertTrue(info_after["active"])
            self.assertAlmostEqual(info_after["film_norm"], info_before["film_norm"], places=4)
            restarted.remove(dict(id=ids[-1]))
            restarted2 = DemoState(device="cpu", root=tmp_root)
            self.assertEqual(restarted2.profile_info()["count"], 4)
            self.assertFalse(restarted2.profile_info()["active"])
            self.assertEqual(restarted2.profile_info()["film_norm"], 0.0)

            # 2. Training CLI produces a real loadable checkpoint on a writer-split synthetic corpus.
            prefix = tmp_root / "tiny"
            u8_chunks = []
            rows = []
            offset = 0
            for writer in ("w1", "w2", "w3"):
                for word in ("cat", "dog"):
                    im = Image.new("L", (100, 40), 255)
                    ImageDraw.Draw(im).text((10, 10), word, fill=0)
                    arr = strip(im)
                    raw = arr.tobytes()
                    u8_chunks.append(raw)
                    rows.append((writer, word, arr.shape[1], offset))
                    offset += len(raw)
            prefix.with_suffix(".u8").write_bytes(b"".join(u8_chunks))
            with prefix.with_suffix(".csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["writer", "text", "width", "offset"])
                w.writerows(rows)
            ckpt = tmp_root / "artifacts" / "tiny.pt"
            res = train_corpus(prefix, ckpt, arch="crnn", epochs=1, batch_size=2, val_writer_fraction=0.34, aug_strength=0.0, device="cpu")
            self.assertTrue(ckpt.is_file())
            self.assertGreater(res["train_words"], 0)
            self.assertGreater(res["val_words"], 0)
            demo2 = DemoState(device="cpu", root=tmp_root)
            self.assertFalse(demo2.untrained)
            self.assertIn("tiny", demo2.available)

    def test_hosted_session_isolation_consent_and_eviction(self):
        """Verify hosted mode enforces opt-in consent, isolates visitor sessions, and evicts LRU."""
        from demo import DemoState

        with tempfile.TemporaryDirectory() as tmp:
            state = DemoState(device="cpu", root=Path(tmp), hosted=True, max_sessions=2)
            self.assertTrue(state.hosted)
            self.assertFalse(state.persistent)
            img = _data_url(_synthetic_word_image())

            # Consent is hard-enforced on user-submitted images in hosted mode.
            with self.assertRaises(PermissionError):
                state.predict(dict(image=img, trim_margin=True), sid="a" * 32)
            with self.assertRaises(PermissionError):
                state.confirm(dict(image=img, text="hi", trim_margin=True), sid="a" * 32)

            # Session A and Session B stay strictly isolated.
            sid_a, sid_b, sid_c = "a" * 32, "b" * 32, "c" * 32
            state.confirm(dict(image=img, text="hi", trim_margin=True, consent=True), sid=sid_a)
            self.assertEqual(state.profile_info(sid_a)["count"], 1)
            self.assertEqual(state.profile_info(sid_b)["count"], 0)

            # LRU cap (max_sessions=2) evicts oldest session A when C joins.
            state.predict(dict(image=img, trim_margin=True, consent=True), sid=sid_c)
            self.assertEqual(state.session_count, 2)
            self.assertEqual(state.profile_info(sid_a)["count"], 0)

            # Explicit delete wipes visitor profile immediately.
            state.confirm(dict(image=img, text="yo", trim_margin=True, consent=True), sid=sid_b)
            res = state.delete_profile(sid_b)
            self.assertEqual(res["profile"]["count"], 0)
            self.assertEqual(state.profile_info(sid_b)["count"], 0)

    def test_smart_trim_and_correct_endpoint(self):
        """Verify smart_trim preserves narrow single-letter headroom and /api/correct updates state."""
        from demo import DemoState, smart_trim

        # Narrow single letter gets vertical padding only in single_letter mode; words stay tight.
        narrow = Image.new("L", (160, 160), 255)
        ImageDraw.Draw(narrow).ellipse((65, 50, 95, 110), outline=0, width=5)
        st = smart_trim(narrow, single_letter=True)
        self.assertGreater(st.height, 62 * 1.6)
        st_word = smart_trim(narrow, single_letter=False)
        self.assertLess(st_word.height, 80)

        wide = Image.new("L", (400, 140), 255)
        ImageDraw.Draw(wide).text((60, 55), "hello", fill=0)
        sw = smart_trim(wide)
        self.assertGreater(sw.width / max(1, sw.height), 1.2)

        # Verify DemoState.correct updates saved label in place and changes exact state.
        with tempfile.TemporaryDirectory() as tmp:
            state = DemoState(device="cpu", root=Path(tmp), persistent=True)
            ids = []
            for i in range(5):
                b = Image.new("L", (160 + i * 10, 48), 255)
                ImageDraw.Draw(b).text((12, 14), f"w{i}", fill=0)
                ids.append(state.confirm(dict(image=_data_url(b), text=f"bad{i}", trim_margin=True))["id"])
            norm_before = state.profile_info()["film_norm"]
            res = state.correct(dict(id=ids[0], text="good0"))
            self.assertEqual(res["text"], "good0")
            labels = [e["text"] for e in res["profile"]["examples"]]
            self.assertIn("good0", labels)
            self.assertNotIn("bad0", labels)
            self.assertNotEqual(res["profile"]["film_norm"], norm_before)
            # Correction survives restart.
            restarted = DemoState(device="cpu", root=Path(tmp), persistent=True)
            self.assertIn("good0", [e["text"] for e in restarted.profile_info()["examples"]])

    def test_best_ensemble_tta_and_beam_rescoring(self):
        """Verify beam-candidate CTC rescoring, slant TTA, and synchronized multi-model 'best' mode."""
        from demo import DemoState
        from glyph_core import DEFAULT_RULE, ctc_rescore_ensemble, discover_models, score_slant_tta, top_k_prefix_beams

        self.assertEqual(DEFAULT_RULE.shrink, 8.0)
        models = discover_models()
        if not models:
            self.skipTest("No trained .pt checkpoints in artifacts/")

        state = DemoState(device="cpu", persistent=False)
        self.assertEqual(state.model_name, "best")
        self.assertTrue(state.best_mode_enabled)
        # Confirm 5 drawn words -> all member engines synchronize and activate together.
        ids = []
        for i in range(5):
            b = Image.new("L", (220, 64), 255)
            ImageDraw.Draw(b).text((24, 18), f"word{i}", fill=0)
            ids.append(state.confirm(dict(image=_data_url(b), text=f"word{i}", trim_margin=True))["id"])
        info = state.profile_info()
        self.assertTrue(info["active"])
        self.assertEqual(info["count"], 5)
        # Verify every member engine received the same 5 words.
        sess = state._get_session()
        for m in state.available:
            self.assertEqual(len(sess.profiles[m]._examples), 5)
        # Slant TTA + beam-candidate rescoring runs end-to-end on real image.
        probe = Image.new("L", (240, 72), 255)
        ImageDraw.Draw(probe).text((30, 22), "hello", fill=0)
        res = state.predict(dict(image=_data_url(probe), trim_margin=True))
        self.assertEqual(res["profile"]["model"], "best")
        self.assertGreater(len(res["slices"]), 0)
        # Verify top_k_prefix_beams & beam_candidates flag directly.
        eng = state.engine
        from glyph_core import strip, trim_margin
        arr = strip(trim_margin(probe))
        tta = score_slant_tta(eng.recognizer, arr, None)
        self.assertEqual(len(tta), 3)
        beams = top_k_prefix_beams(tta[1], beam_size=4)
        self.assertGreaterEqual(len(beams), 1)
        self.assertTrue(ctc_rescore_ensemble(tta, [0.6, 1.0, 0.6], beam_candidates=True))
        # Correct + remove propagate to every member engine with exact unlearning.
        state.correct(dict(id=ids[0], text="fixed0"))
        for m in state.available:
            self.assertIn("fixed0", [e.text for e in sess.profiles[m]._examples.values()])
        state.remove(dict(id=ids[-1]))
        self.assertFalse(state.profile_info()["active"])
        self.assertEqual(state.profile_info()["film_norm"], 0.0)

    def test_charnet_film_unlearning_and_demo_letter_mode(self):
        """Verify char_strip, CharNet FiLM gradients, persistence, exact unlearning, and fallback."""
        from demo import DemoState

        # 1. Geometry and thin-stroke handling of char_strip.
        im = Image.new("L", (140, 140), 255)
        ImageDraw.Draw(im).ellipse((40, 30, 100, 110), outline=0, width=2)
        arr = char_strip(im)
        self.assertEqual(arr.shape, (28, 28))
        self.assertEqual(arr.dtype, np.uint8)
        self.assertTrue(arr.any())
        self.assertGreater(int(arr.max()), 150)

        # 2. Finite-difference FiLM gradient parity on CharNet in float64.
        torch.manual_seed(19)
        m64 = CharNet(dropout=0.0).double().eval().requires_grad_(False)
        x64 = torch.from_numpy(arr[None, None].astype(np.float64) / 255.0)
        x64 = x64 + 1e-3 * torch.randn_like(x64)
        c0 = torch.zeros(1, code_size(m64), dtype=torch.float64, requires_grad=True)
        loss0 = torch.nn.functional.cross_entropy(
            char_logits_with_code(m64, x64, c0) / 1.5,
            torch.tensor([CHAR_INDEX["O"]], dtype=torch.long),
            reduction="sum",
        )
        (g,) = torch.autograd.grad(loss0, (c0,))
        eps = 1e-5
        for coord in (0, 19, 111, code_size(m64) - 1):
            cp = torch.zeros(1, code_size(m64), dtype=torch.float64)
            cn = torch.zeros(1, code_size(m64), dtype=torch.float64)
            cp[0, coord] = eps
            cn[0, coord] = -eps
            with torch.no_grad():
                lp = torch.nn.functional.cross_entropy(
                    char_logits_with_code(m64, x64, cp) / 1.5,
                    torch.tensor([CHAR_INDEX["O"]], dtype=torch.long),
                    reduction="sum",
                )
                ln = torch.nn.functional.cross_entropy(
                    char_logits_with_code(m64, x64, cn) / 1.5,
                    torch.tensor([CHAR_INDEX["O"]], dtype=torch.long),
                    reduction="sum",
                )
            fd = float((lp - ln) / (2 * eps))
            self.assertAlmostEqual(float(g[0, coord]), fd, delta=max(1e-5, 1e-3 * abs(fd)))

        # 3. DemoState integration with saved charnet.pt: predict, persist, correct, exact unlearn.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            # Without charnet.pt -> graceful fallback to word model CTC scoring.
            fb = DemoState(device="cpu", root=tmp_root, persistent=False)
            self.assertIsNone(fb.char_rec)
            fb_pred = fb.predict(dict(image=_data_url(im), trim_margin=True, single_letter=True))
            self.assertEqual(fb_pred["mode_kind"], "letter")
            self.assertFalse(fb_pred["profile"]["char_profile"]["available"])

            # Save a tiny CharNet checkpoint inside tmp_root/artifacts/charnet.pt.
            torch.manual_seed(23)
            model = CharNet(dropout=0.25).eval()
            ckpt = tmp_root / "artifacts" / "charnet.pt"
            save_char_checkpoint(model, ckpt, model_config=dict(dropout=0.25))
            loaded, _ = load_char_checkpoint(ckpt, "cpu")
            self.assertEqual(len(bn_channels(loaded)), len(bn_channels(model)))
            self.assertEqual(len(CHAR_ALPHABET), 62)

            st = DemoState(device="cpu", root=tmp_root, persistent=True)
            self.assertIsNotNone(st.char_rec)
            pred = st.predict(dict(image=_data_url(im), trim_margin=True, single_letter=True))
            self.assertEqual(pred["mode_kind"], "letter")
            self.assertEqual(len(pred["slices"]), 3)
            self.assertTrue(pred["profile"]["char_profile"]["available"])
            self.assertFalse(pred["profile"]["char_profile"]["active"])

            # Confirm 3 distinct drawn glyphs -> activates letter profile.
            ids = []
            for i, ch in enumerate(("a", "b", "c")):
                glyph = Image.new("L", (140, 140), 255)
                d = ImageDraw.Draw(glyph)
                d.ellipse((35 + i * 5, 35, 100 - i * 4, 105), outline=0, width=6)
                d.line([(40, 35 + i * 10), (95, 100 - i * 8)], fill=0, width=5)
                res = st.confirm(dict(image=_data_url(glyph), text=ch, single_letter=True))
                self.assertTrue(res["id"].startswith("ch_"))
                ids.append(res["id"])
            cp_before = st.profile_info()["char_profile"]
            self.assertTrue(cp_before["active"])
            self.assertEqual(cp_before["count"], 3)
            self.assertGreater(cp_before["film_norm"], 0.0)

            # Persistence across restart.
            restarted = DemoState(device="cpu", root=tmp_root, persistent=True)
            cp_re = restarted.profile_info()["char_profile"]
            self.assertEqual(cp_re["count"], 3)
            self.assertAlmostEqual(cp_re["film_norm"], cp_before["film_norm"], places=4)

            # Edit / correct updates FiLM direction in place.
            cor = restarted.correct(dict(id=ids[0], text="Z"))
            self.assertNotEqual(cor["profile"]["char_profile"]["film_norm"], cp_before["film_norm"])

            # Exact unlearning on remove below minimum (3 -> 2).
            rem = restarted.remove(dict(id=ids[-1]))
            self.assertFalse(rem["profile"]["char_profile"]["active"])
            self.assertEqual(rem["profile"]["char_profile"]["film_norm"], 0.0)

            # Reset clears letter profile cleanly.
            rst = restarted.reset()
            self.assertEqual(rst["profile"]["char_profile"]["count"], 0)

            # Reject multi-character label in Letter mode.
            with self.assertRaises(ValueError):
                restarted.confirm(dict(image=_data_url(im), text="ab", single_letter=True))

            # Verify CharRecognizer standalone API.
            rec = CharRecognizer(ckpt, device="cpu")
            self.assertEqual(len(rec.predict(arr, topk=3)), 3)


if __name__ == "__main__":
    unittest.main()
