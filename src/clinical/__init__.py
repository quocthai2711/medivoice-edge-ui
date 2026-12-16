"""Clinical helpers on top of the translation pipeline (no ML models).

* ``emergency``: curated emergency-phrase matcher (configs/emergency_terms.json).
* ``visit_summary``: deterministic bilingual visit summary from the session's turns.
* ``summary_qr``: plain-text QR codes carrying that summary (vendored ``qrcodegen``, MIT).
"""
