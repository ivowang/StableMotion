"""Apply AES to SIR samples and their warped DIR-D masks."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stablemotion_aes import adaptive_ensemble, main


if __name__ == "__main__":
    main()
