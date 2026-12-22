from tokenizer.bpe import NovaBPETokenizer


def test_lossless_roundtrip_and_unicode() -> None:
    corpus = (
        "Once upon a time, Lily saw a blue bird! "
        "She smiled and said, 'Hello, bird!' 12345.\n"
        "Café naïve résumé 🚀 <|endoftext|>\n"
    ) * 5
    tok = NovaBPETokenizer()
    tok.train(corpus, vocab_size=320, min_pair_freq=2, verbose=False)

    test_str = "Lily's bird flew 42 meters! Café 🚀\n<|endoftext|>Next story."
    ids = tok.encode(test_str)
    assert tok.decode(ids) == test_str
    assert tok.eos_token_id in ids


def test_special_token_never_merged_with_neighbors() -> None:
    corpus = "end.<|endoftext|>start " * 10
    tok = NovaBPETokenizer()
    tok.train(corpus, vocab_size=300, min_pair_freq=2, verbose=False)

    ids = tok.encode("end.<|endoftext|>start")
    assert ids.count(tok.eos_token_id) == 1
    assert tok.decode(ids) == "end.<|endoftext|>start"


def test_save_and_load_parity(tmp_path) -> None:
    corpus = "A little cat played in the sunny garden with a red ball. " * 20
    tok = NovaBPETokenizer()
    tok.train(corpus, vocab_size=320, min_pair_freq=2, verbose=False)

    out_file = tmp_path / "nova_test.json"
    tok.save(out_file)
    reloaded = NovaBPETokenizer.load(out_file)

    sample = "The cat found a red ball in the garden! <|endoftext|>"
    assert reloaded.encode(sample) == tok.encode(sample)
    assert reloaded.decode(reloaded.encode(sample)) == sample


def test_training_is_deterministic() -> None:
    corpus = "one two three one two three one two " * 10
    a = NovaBPETokenizer()
    b = NovaBPETokenizer()
    a.train(corpus, vocab_size=290, min_pair_freq=2, verbose=False)
    b.train(corpus, vocab_size=290, min_pair_freq=2, verbose=False)
    assert a.merges == b.merges