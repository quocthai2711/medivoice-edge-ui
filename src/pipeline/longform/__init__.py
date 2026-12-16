"""Long-passage translation ("Đoạn dài"): one speaker talks for minutes; the app finds the
sentence ends (words + pauses + punctuation, not pauses alone), translates sentence by
sentence while the speaker goes on, and keeps the bilingual passage.

* ``boundary``   sentence-end probability of a gap between two recognised words
* ``segmenter``  streaming segmentation with re-decoding of the open tail
* ``decoders``   in-process transducer (word timestamps), worker (text only), scripted
* ``session``    one live session: capture or file, segmenter thread, MT thread, read-aloud
* ``fake``       the scripted, labelled-simulated passage for MEDIVOICE_WEB_FAKE=1
"""

from src.pipeline.longform.segmenter import (  # noqa: F401
    DecodeResult,
    LongFormSegmenter,
    SegmenterConfig,
    Sentence,
    Word,
    dedupe_overlap,
)
