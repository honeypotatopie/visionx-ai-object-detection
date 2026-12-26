# VisionX AI attributions

## Original software

The project owner licenses the original VisionX AI application, including its Streamlit pages, detection pipeline, analytics, tests and tools, under the [GNU Affero General Public License, version 3 only](LICENSE).

`SPDX-License-Identifier: AGPL-3.0-only`

The [SPDX entry](https://spdx.org/licenses/AGPL-3.0-only.html) distinguishes this choice from the example notice at the end of the [GNU license text](https://www.gnu.org/licenses/agpl-3.0.html). The example does not extend the project's license to later versions.

Third parties retain their rights in software, models, trademarks, designs and media. Attribution alone grants no redistribution rights. Check the notices supplied with the exact artifacts you redistribute.

## Ultralytics software and weights

VisionX AI integrates **Ultralytics YOLO11n** for detection and **Ultralytics' ByteTrack implementation** for tracking. Ultralytics publishes the [Python package and source](https://github.com/ultralytics/ultralytics) and the [YOLO11 models](https://docs.ultralytics.com/models/yolo11/). This installation uses `ultralytics` 8.4.236 under the [upstream AGPL-3.0 terms](https://www.ultralytics.com/license). Those terms also apply to the pretrained model. The upstream package declares `AGPL-3.0` in its metadata. The project's version-only choice applies to VisionX AI's own code.

The Git repository excludes the pretrained checkpoint. Obtain it separately using the [model setup guide](models/README.md). Excluding the weights does not remove the licensing obligations for the software integration. The dependency graph also includes the Ultralytics profiler (`ultralytics-thop`) and platform SDK (`ultralytics-platform`). Their versions and upstream license declarations appear below.

## Python dependency inventory

The Windows CPython 3.14.2 environment contained **85 distributions** reachable from [requirements.txt](requirements.txt), including testing and profiling tools. The 15 explicitly listed requirements are direct. Following installed `Requires-Dist` metadata with active environment markers and requested extras added 70 transitive distributions. A package listed at the root stays direct even if another package also requires it. For example, `torchvision` arrives through Ultralytics, while `aiortc` is explicitly listed.

Versions describe this environment. Other installations can resolve different versions. License labels reflect installed metadata and package notices. Upstream license links follow the projects' development branches and may change. For a release, use the notices shipped with the installed versions, including any additional terms for bundled components.

### Direct dependencies (15)

| Package | Version | Direct/Transitive | License | Official Repository | License URL |
|---|---|---|---|---|---|
| aiortc | 1.18.0 | Direct | BSD-3-Clause | [aiortc/aiortc](https://github.com/aiortc/aiortc) | [License](https://raw.githubusercontent.com/aiortc/aiortc/HEAD/LICENSE) |
| av | 19.1.0 | Direct | BSD-3-Clause | [PyAV-Org/PyAV](https://github.com/PyAV-Org/PyAV) | [License](https://raw.githubusercontent.com/PyAV-Org/PyAV/HEAD/LICENSE.txt) |
| huggingface-hub | 1.33.0 | Direct | Apache-2.0 | [huggingface/huggingface_hub](https://github.com/huggingface/huggingface_hub) | [License](https://raw.githubusercontent.com/huggingface/huggingface_hub/HEAD/LICENSE) |
| lap | 0.5.14 | Direct | BSD-2-Clause | [gatagat/lap](https://github.com/gatagat/lap) | [License](https://raw.githubusercontent.com/gatagat/lap/HEAD/LICENSE) |
| numpy | 2.5.5 | Direct | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | [numpy/numpy](https://github.com/numpy/numpy) | [License](https://raw.githubusercontent.com/numpy/numpy/HEAD/LICENSE.txt) |
| opencv-python | 5.1.0.95 | Direct | MIT (packaging), Apache-2.0 (OpenCV) | [opencv/opencv-python](https://github.com/opencv/opencv-python) | [License](https://raw.githubusercontent.com/opencv/opencv-python/HEAD/LICENSE.txt) |
| pandas | 3.1.2 | Direct | BSD-3-Clause | [pandas-dev/pandas](https://github.com/pandas-dev/pandas) | [License](https://raw.githubusercontent.com/pandas-dev/pandas/HEAD/LICENSE) |
| pillow | 13.0.0 | Direct | MIT-CMU | [python-pillow/Pillow](https://github.com/python-pillow/Pillow) | [License](https://raw.githubusercontent.com/python-pillow/Pillow/HEAD/LICENSE) |
| plotly | 7.2.0 | Direct | MIT | [plotly/plotly.py](https://github.com/plotly/plotly.py) | [License](https://raw.githubusercontent.com/plotly/plotly.py/HEAD/LICENSE.txt) |
| psutil | 7.2.2 | Direct | BSD-3-Clause | [giampaolo/psutil](https://github.com/giampaolo/psutil) | [License](https://raw.githubusercontent.com/giampaolo/psutil/HEAD/LICENSE) |
| pytest | 9.2.0 | Direct | MIT | [pytest-dev/pytest](https://github.com/pytest-dev/pytest) | [License](https://raw.githubusercontent.com/pytest-dev/pytest/HEAD/LICENSE) |
| streamlit | 1.68.0 | Direct | Apache-2.0 | [streamlit/streamlit](https://github.com/streamlit/streamlit) | [License](https://raw.githubusercontent.com/streamlit/streamlit/HEAD/LICENSE) |
| streamlit-webrtc | 0.79.1 | Direct | MIT | [whitphx/streamlit-webrtc](https://github.com/whitphx/streamlit-webrtc) | [License](https://raw.githubusercontent.com/whitphx/streamlit-webrtc/HEAD/LICENSE) |
| torch | 2.15.0 | Direct | BSD-3-Clause core and bundled terms below | [pytorch/pytorch](https://github.com/pytorch/pytorch) | [License](https://raw.githubusercontent.com/pytorch/pytorch/main/LICENSE) |
| ultralytics | 8.4.236 | Direct | AGPL-3.0 | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | [License](https://raw.githubusercontent.com/ultralytics/ultralytics/HEAD/LICENSE) |

### Transitive dependencies (70)

| Package | Version | Direct/Transitive | License | Official Repository | License URL |
|---|---|---|---|---|---|
| aioice | 0.15.1 | Transitive | BSD-3-Clause | [aiortc/aioice](https://github.com/aiortc/aioice) | [License](https://raw.githubusercontent.com/aiortc/aioice/HEAD/LICENSE) |
| altair | 6.4.0 | Transitive | BSD-3-Clause | [vega/altair](https://github.com/vega/altair) | [License](https://raw.githubusercontent.com/vega/altair/HEAD/LICENSE) |
| anyio | 4.16.0 | Transitive | MIT | [agronholm/anyio](https://github.com/agronholm/anyio) | [License](https://raw.githubusercontent.com/agronholm/anyio/HEAD/LICENSE) |
| attrs | 26.1.0 | Transitive | MIT | [python-attrs/attrs](https://github.com/python-attrs/attrs) | [License](https://raw.githubusercontent.com/python-attrs/attrs/HEAD/LICENSE) |
| certifi | 2026.11.20 | Transitive | MPL-2.0 | [certifi/python-certifi](https://github.com/certifi/python-certifi) | [License](https://raw.githubusercontent.com/certifi/python-certifi/HEAD/LICENSE) |
| cffi | 2.1.1 | Transitive | MIT-0 | [python-cffi/cffi](https://github.com/python-cffi/cffi) | [License](https://raw.githubusercontent.com/python-cffi/cffi/HEAD/LICENSE) |
| charset-normalizer | 3.5.3 | Transitive | MIT | [jawah/charset_normalizer](https://github.com/jawah/charset_normalizer) | [License](https://raw.githubusercontent.com/jawah/charset_normalizer/HEAD/LICENSE) |
| click | 8.5.1 | Transitive | BSD-3-Clause | [pallets/click](https://github.com/pallets/click) | [License](https://raw.githubusercontent.com/pallets/click/HEAD/LICENSE.txt) |
| colorama | 0.4.6 | Transitive | BSD-3-Clause | [tartley/colorama](https://github.com/tartley/colorama) | [License](https://raw.githubusercontent.com/tartley/colorama/HEAD/LICENSE.txt) |
| contourpy | 1.4.0 | Transitive | BSD-3-Clause | [contourpy/contourpy](https://github.com/contourpy/contourpy) | [License](https://raw.githubusercontent.com/contourpy/contourpy/HEAD/LICENSE) |
| cryptography | 51.0.1 | Transitive | Apache-2.0 OR BSD-3-Clause | [pyca/cryptography](https://github.com/pyca/cryptography) | [License](https://raw.githubusercontent.com/pyca/cryptography/HEAD/LICENSE) |
| cycler | 0.12.1 | Transitive | BSD-3-Clause | [matplotlib/cycler](https://github.com/matplotlib/cycler) | [License](https://raw.githubusercontent.com/matplotlib/cycler/HEAD/LICENSE) |
| dnspython | 2.9.2 | Transitive | ISC | [rthalley/dnspython](https://github.com/rthalley/dnspython) | [License](https://raw.githubusercontent.com/rthalley/dnspython/HEAD/LICENSE) |
| filelock | 4.5.3 | Transitive | MIT | [tox-dev/filelock](https://github.com/tox-dev/filelock) | [License](https://raw.githubusercontent.com/tox-dev/filelock/HEAD/LICENSE) |
| fonttools | 4.69.1 | Transitive | MIT | [fonttools/fonttools](https://github.com/fonttools/fonttools) | [License](https://raw.githubusercontent.com/fonttools/fonttools/HEAD/LICENSE) |
| fsspec | 2026.9.0 | Transitive | BSD-3-Clause | [fsspec/filesystem_spec](https://github.com/fsspec/filesystem_spec) | [License](https://raw.githubusercontent.com/fsspec/filesystem_spec/HEAD/LICENSE) |
| google-crc32c | 1.9.1 | Transitive | Apache-2.0 | [googleapis/google-cloud-python](https://github.com/googleapis/google-cloud-python) | [License](https://raw.githubusercontent.com/googleapis/google-cloud-python/HEAD/packages/google-crc32c/LICENSE) |
| h11 | 0.16.0 | Transitive | MIT | [python-hyper/h11](https://github.com/python-hyper/h11) | [License](https://raw.githubusercontent.com/python-hyper/h11/HEAD/LICENSE.txt) |
| hf-xet | 1.8.2 | Transitive | Apache-2.0 | [huggingface/xet-core](https://github.com/huggingface/xet-core) | [License](https://raw.githubusercontent.com/huggingface/xet-core/HEAD/LICENSE) |
| httpcore | 1.0.9 | Transitive | BSD-3-Clause | [encode/httpcore](https://github.com/encode/httpcore) | [License](https://raw.githubusercontent.com/encode/httpcore/HEAD/LICENSE.md) |
| httpcore2 | 2.18.1 | Transitive | BSD-3-Clause | [pydantic/httpx2](https://github.com/pydantic/httpx2) | [License](https://raw.githubusercontent.com/pydantic/httpx2/HEAD/src/httpcore2/LICENSE.md) |
| httpx | 0.29.0 | Transitive | BSD-3-Clause | [encode/httpx](https://github.com/encode/httpx) | [License](https://raw.githubusercontent.com/encode/httpx/HEAD/LICENSE.md) |
| httpx2 | 2.18.1 | Transitive | BSD-3-Clause | [pydantic/httpx2](https://github.com/pydantic/httpx2) | [License](https://raw.githubusercontent.com/pydantic/httpx2/HEAD/LICENSE.md) |
| idna | 3.22 | Transitive | BSD-3-Clause | [kjd/idna](https://github.com/kjd/idna) | [License](https://raw.githubusercontent.com/kjd/idna/HEAD/LICENSE.md) |
| ifaddr | 0.2.0 | Transitive | MIT | [pydron/ifaddr](https://github.com/pydron/ifaddr) | [License](https://raw.githubusercontent.com/pydron/ifaddr/HEAD/LICENSE.txt) |
| iniconfig | 2.3.1 | Transitive | MIT | [pytest-dev/iniconfig](https://github.com/pytest-dev/iniconfig) | [License](https://raw.githubusercontent.com/pytest-dev/iniconfig/HEAD/LICENSE) |
| itsdangerous | 2.2.0 | Transitive | BSD-3-Clause | [pallets/itsdangerous](https://github.com/pallets/itsdangerous) | [License](https://raw.githubusercontent.com/pallets/itsdangerous/HEAD/LICENSE.txt) |
| jinja2 | 3.1.6 | Transitive | BSD-3-Clause | [pallets/jinja](https://github.com/pallets/jinja) | [License](https://raw.githubusercontent.com/pallets/jinja/HEAD/LICENSE.txt) |
| jsonschema | 4.26.0 | Transitive | MIT | [python-jsonschema/jsonschema](https://github.com/python-jsonschema/jsonschema) | [License](https://raw.githubusercontent.com/python-jsonschema/jsonschema/HEAD/COPYING) |
| jsonschema-specifications | 2025.9.1 | Transitive | MIT | [python-jsonschema/jsonschema-specifications](https://github.com/python-jsonschema/jsonschema-specifications) | [License](https://raw.githubusercontent.com/python-jsonschema/jsonschema-specifications/HEAD/COPYING) |
| kiwisolver | 1.5.1 | Transitive | BSD-3-Clause | [nucleic/kiwi](https://github.com/nucleic/kiwi) | [License](https://raw.githubusercontent.com/nucleic/kiwi/HEAD/LICENSE) |
| markupsafe | 3.0.4 | Transitive | BSD-3-Clause | [pallets/markupsafe](https://github.com/pallets/markupsafe) | [License](https://raw.githubusercontent.com/pallets/markupsafe/HEAD/LICENSE.txt) |
| matplotlib | 3.11.2 | Transitive | Matplotlib license (1.3.0 and later) | [matplotlib/matplotlib](https://github.com/matplotlib/matplotlib) | [License](https://raw.githubusercontent.com/matplotlib/matplotlib/HEAD/LICENSE/LICENSE) |
| mpmath | 1.3.0 | Transitive | BSD-3-Clause | [fredrik-johansson/mpmath](https://github.com/fredrik-johansson/mpmath) | [License](https://raw.githubusercontent.com/fredrik-johansson/mpmath/HEAD/LICENSE) |
| narwhals | 2.31.0 | Transitive | MIT | [narwhals-dev/narwhals](https://github.com/narwhals-dev/narwhals) | [License](https://raw.githubusercontent.com/narwhals-dev/narwhals/HEAD/LICENSE.md) |
| networkx | 3.7 | Transitive | BSD-3-Clause | [networkx/networkx](https://github.com/networkx/networkx) | [License](https://raw.githubusercontent.com/networkx/networkx/HEAD/LICENSE.txt) |
| nvidia-ml-py | 13.620.70 | Transitive | BSD-3-Clause | UNKNOWN ([NVIDIA release on PyPI](https://pypi.org/project/nvidia-ml-py/13.620.70/)) | UNKNOWN (see `pynvml.py`) |
| packaging | 26.4 | Transitive | Apache-2.0 OR BSD-2-Clause | [pypa/packaging](https://github.com/pypa/packaging) | [License](https://raw.githubusercontent.com/pypa/packaging/HEAD/LICENSE) |
| pluggy | 1.7.0 | Transitive | MIT | [pytest-dev/pluggy](https://github.com/pytest-dev/pluggy) | [License](https://raw.githubusercontent.com/pytest-dev/pluggy/HEAD/LICENSE) |
| polars | 2.2.0 | Transitive | MIT | [pola-rs/polars](https://github.com/pola-rs/polars) | [License](https://raw.githubusercontent.com/pola-rs/polars/HEAD/LICENSE) |
| polars-runtime-32 | 2.2.0 | Transitive | MIT | [pola-rs/polars](https://github.com/pola-rs/polars) | [License](https://raw.githubusercontent.com/pola-rs/polars/HEAD/LICENSE) |
| protobuf | 7.37.0 | Transitive | BSD-3-Clause | [protocolbuffers/protobuf](https://github.com/protocolbuffers/protobuf) | [License](https://raw.githubusercontent.com/protocolbuffers/protobuf/HEAD/LICENSE) |
| pyarrow | 26.0.1 | Transitive | Apache-2.0 | [apache/arrow](https://github.com/apache/arrow) | [License](https://raw.githubusercontent.com/apache/arrow/HEAD/LICENSE.txt) |
| pycparser | 3.12 | Transitive | BSD-3-Clause | [eliben/pycparser](https://github.com/eliben/pycparser) | [License](https://raw.githubusercontent.com/eliben/pycparser/HEAD/LICENSE) |
| pydeck | 0.9.4 | Transitive | Apache License 2.0 | [visgl/deck.gl](https://github.com/visgl/deck.gl) | [License](https://raw.githubusercontent.com/visgl/deck.gl/HEAD/bindings/pydeck/LICENSE.txt) |
| pyee | 16.1.1 | Transitive | MIT | [jfhbrook/pyee](https://github.com/jfhbrook/pyee) | [License](https://raw.githubusercontent.com/jfhbrook/pyee/HEAD/LICENSE) |
| pygments | 2.21.0 | Transitive | BSD-2-Clause | [pygments/pygments](https://github.com/pygments/pygments) | [License](https://raw.githubusercontent.com/pygments/pygments/HEAD/LICENSE) |
| pylibsrtp | 1.2.0 | Transitive | BSD-3-Clause | [aiortc/pylibsrtp](https://github.com/aiortc/pylibsrtp) | [License](https://raw.githubusercontent.com/aiortc/pylibsrtp/HEAD/LICENSE) |
| pyopenssl | 26.5.1 | Transitive | Apache-2.0 | [pyca/pyopenssl](https://github.com/pyca/pyopenssl) | [License](https://raw.githubusercontent.com/pyca/pyopenssl/HEAD/LICENSE) |
| pyparsing | 3.3.3 | Transitive | MIT | [pyparsing/pyparsing](https://github.com/pyparsing/pyparsing) | [License](https://raw.githubusercontent.com/pyparsing/pyparsing/HEAD/LICENSE) |
| python-dateutil | 4.0.0 | Transitive | BSD-3-Clause and Apache-2.0 by contribution | [dateutil/dateutil](https://github.com/dateutil/dateutil) | [License](https://raw.githubusercontent.com/dateutil/dateutil/HEAD/LICENSE) |
| python-multipart | 0.0.34 | Transitive | Apache-2.0 | [Kludex/python-multipart](https://github.com/Kludex/python-multipart) | [License](https://raw.githubusercontent.com/Kludex/python-multipart/HEAD/LICENSE.txt) |
| pyyaml | 6.0.5 | Transitive | MIT | [yaml/pyyaml](https://github.com/yaml/pyyaml) | [License](https://raw.githubusercontent.com/yaml/pyyaml/HEAD/LICENSE) |
| referencing | 0.37.0 | Transitive | MIT | [python-jsonschema/referencing](https://github.com/python-jsonschema/referencing) | [License](https://raw.githubusercontent.com/python-jsonschema/referencing/HEAD/COPYING) |
| requests | 2.34.2 | Transitive | Apache-2.0 | [psf/requests](https://github.com/psf/requests) | [License](https://raw.githubusercontent.com/psf/requests/HEAD/LICENSE) |
| rpds-py | 2026.9.1 | Transitive | MIT | [crate-py/rpds](https://github.com/crate-py/rpds) | [License](https://raw.githubusercontent.com/crate-py/rpds/HEAD/LICENSE) |
| setuptools | 84.2.1 | Transitive | MIT | [pypa/setuptools](https://github.com/pypa/setuptools) | [License](https://raw.githubusercontent.com/pypa/setuptools/HEAD/LICENSE) |
| starlette | 1.10.0 | Transitive | BSD-3-Clause | [Kludex/starlette](https://github.com/Kludex/starlette) | [License](https://raw.githubusercontent.com/Kludex/starlette/HEAD/LICENSE.md) |
| sympy | 1.14.0 | Transitive | BSD-3-Clause | [sympy/sympy](https://github.com/sympy/sympy) | [License](https://raw.githubusercontent.com/sympy/sympy/HEAD/LICENSE) |
| torchvision | 0.29.2 | Transitive | BSD-3-Clause | [pytorch/vision](https://github.com/pytorch/vision) | [License](https://raw.githubusercontent.com/pytorch/vision/HEAD/LICENSE) |
| tqdm | 4.70.2 | Transitive | MPL-2.0 AND MIT | [tqdm/tqdm](https://github.com/tqdm/tqdm) | [License](https://raw.githubusercontent.com/tqdm/tqdm/HEAD/LICENCE) |
| truststore | 0.10.5 | Transitive | MIT | [sethmlarson/truststore](https://github.com/sethmlarson/truststore) | [License](https://raw.githubusercontent.com/sethmlarson/truststore/HEAD/LICENSE) |
| typing-extensions | 4.16.0 | Transitive | PSF-2.0 | [python/typing_extensions](https://github.com/python/typing_extensions) | [License](https://raw.githubusercontent.com/python/typing_extensions/HEAD/LICENSE) |
| tzdata | 2026.6 | Transitive | Apache-2.0 | [python/tzdata](https://github.com/python/tzdata) | [License](https://raw.githubusercontent.com/python/tzdata/HEAD/LICENSE) |
| ultralytics-platform | 0.2.6 | Transitive | AGPL-3.0-only | [ultralytics/sdk](https://github.com/ultralytics/sdk) | [License](https://raw.githubusercontent.com/ultralytics/sdk/HEAD/LICENSE) |
| ultralytics-thop | 2.2.5 | Transitive | AGPL-3.0 | [ultralytics/thop](https://github.com/ultralytics/thop) | [License](https://raw.githubusercontent.com/ultralytics/thop/HEAD/LICENSE) |
| urllib3 | 2.8.0 | Transitive | MIT | [urllib3/urllib3](https://github.com/urllib3/urllib3) | [License](https://raw.githubusercontent.com/urllib3/urllib3/HEAD/LICENSE.txt) |
| uvicorn | 0.56.0 | Transitive | BSD-3-Clause | [Kludex/uvicorn](https://github.com/Kludex/uvicorn) | [License](https://raw.githubusercontent.com/Kludex/uvicorn/HEAD/LICENSE.md) |
| watchdog | 7.1.1 | Transitive | Apache-2.0 | [gorakhargosh/watchdog](https://github.com/gorakhargosh/watchdog) | [License](https://raw.githubusercontent.com/gorakhargosh/watchdog/HEAD/LICENSE) |
| websockets | 17.4 | Transitive | BSD-3-Clause | [python-websockets/websockets](https://github.com/python-websockets/websockets) | [License](https://raw.githubusercontent.com/python-websockets/websockets/HEAD/LICENSE) |

### Package notices and native binaries

The tables describe Python distributions. Native libraries, codecs, fonts and browser assets can have separate terms. This source repository does not ship the virtual environment. Before distributing an executable, wheel bundle or container, check the exact binaries and include their required licenses, notices and corresponding source where applicable.

- **PyTorch and TorchVision.** The installed `torch` distribution declares `Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib`. Preserve the individual notices under its distribution's `licenses/third_party/` directory. TorchVision has a separate BSD-3-Clause license.
- **OpenCV.** The Python packaging code has an MIT license. [OpenCV itself](https://raw.githubusercontent.com/opencv/opencv/5.x/LICENSE) uses Apache-2.0. The Windows wheel contains `opencv_videoio_ffmpeg510_64.dll`. Its [third-party notices](https://raw.githubusercontent.com/opencv/opencv-python/HEAD/LICENSE-3RD-PARTY.txt) include the LGPL 2.1 text for FFmpeg. Inspect that binary independently of PyAV.
- **PyAV and FFmpeg.** PyAV's BSD-3-Clause license covers its bindings. In this Windows build the FFmpeg libraries reported LGPL version 3 or later, including libavcodec 63.24.100 and libavformat 63.16.100. The build configuration also lists `--enable-libx264` and `--enable-libx265`, and both DLLs are present. [FFmpeg's license notes](https://ffmpeg.org/doxygen/trunk/md_LICENSE.html) flag these libraries for GPL review. The effective terms for redistributing this combination are **UNKNOWN** pending verification of the specific build and its codec licenses. Check [FFmpeg's distribution guidance](https://ffmpeg.org/legal.html) and the other bundled libraries, including dav1d, SVT-AV1, libvpx, Opus and WebP.
- **Numerical and data libraries.** NumPy's expression includes bundled code. Retain the separate license files supplied with NumPy and pandas and the `LICENSE.txt` and `NOTICE.txt` supplied with PyArrow. For `python-dateutil`, the installed metadata lists BSD-3-Clause, while the shipped license also specifies Apache-2.0 for later and relicensed contributions.
- **NVIDIA bindings.** The header in the installed `pynvml.py` contains the three-clause BSD terms. The distribution metadata points to a support forum. A dedicated official source repository and standalone license URL for this release could not be verified, so those fields are **UNKNOWN**.

## Fonts and icons

[Dashboard CSS](app/components/visionx.css) names these families. The browser uses available fonts and falls back to Segoe UI, Arial or generic sans-serif for text, and Consolas or generic monospace for code. This repository supplies no standalone font files or copies of system fonts.

| Resource | Use | Upstream license |
|---|---|---|
| Wix Madefor Display | Headings | [SIL Open Font License 1.1](https://raw.githubusercontent.com/google/fonts/main/ofl/wixmadefordisplay/OFL.txt) |
| Instrument Sans | Body and camera controls | [SIL Open Font License 1.1](https://raw.githubusercontent.com/google/fonts/main/ofl/instrumentsans/OFL.txt) |
| Source Code Pro | Monospaced text | [SIL Open Font License 1.1](https://raw.githubusercontent.com/google/fonts/main/ofl/sourcecodepro/OFL.txt) |
| [Google Material Symbols](https://developers.google.com/fonts/docs/material_symbols) | Streamlit `:material/…:` icons for navigation and controls | [Apache-2.0](https://raw.githubusercontent.com/google/material-design-icons/master/LICENSE) |

## Screenshot and test media

The project owner confirmed the following permissions for the [public portfolio gallery](README.md#application-screenshots). They apply to the media as displayed in these screenshots. They do not authorize broader reuse or separate distribution of the original media.

| Screenshot | Depicted media | Permission |
|---|---|---|
| [Image detection](assets/screenshots/image-detection.png) | London photograph | OWNER-CONFIRMED PERMISSION FOR VISIONX AI PORTFOLIO PUBLICATION |
| [Video detection](assets/screenshots/video-detection.png) | Traffic video frame | OWNER-CONFIRMED PERMISSION FOR VISIONX AI PORTFOLIO PUBLICATION |
| [Live webcam](assets/screenshots/live-webcam.png) | Physical webcam capture | OWNER-CONFIRMED PERMISSION FOR VISIONX AI PORTFOLIO PUBLICATION |

The [dashboard](assets/screenshots/home.png), [objects table](assets/screenshots/detected-objects.png) and [live charts](assets/screenshots/live-analytics.png) show application data. The inference tests and historical virtual camera measurements used the separate `bus.jpg` sample supplied by Ultralytics. The portfolio permissions above do not apply to that sample.

## Engineering and design references

- **[PaddleDetection release 2.9](https://github.com/PaddlePaddle/PaddleDetection/tree/release/2.9)** ([Apache-2.0](https://raw.githubusercontent.com/PaddlePaddle/PaddleDetection/release/2.9/LICENSE)) informed the [engineering review](docs/vision-audit.md). VisionX AI runs Ultralytics for detection and tracking. The PaddleDetection ZIP and extracted reference tree remain outside Git.
- **Stitch** provided visual direction during UI development. The reference archive and its embedded assets remain outside the public repository. VisionX AI claims no ownership of the original reference.

## Distribution and remote access

Consult [AGPL sections 0, 4–6 and 13](LICENSE) for the conditions that apply to a particular release.

- When conveying covered source, preserve applicable copyright, license and warranty notices and provide the license. For a modified covered work, identify changes and relevant dates, and apply section 5 to the whole covered work. Section 5(d) addresses prominent legal notices in interactive interfaces and includes an exception for existing interfaces that lacked such notices.
- When conveying covered object code, provide the matching machine-readable Corresponding Source through a method permitted by section 6. Check whether installation information is also required.
- When a modified covered version supports remote interaction, section 13 requires a prominent offer to all remote users of free network access to that version's Corresponding Source. For a hosted deployment, link to the exact deployed revision with the necessary build and installation scripts. A link to a moving branch can point to a different version.
