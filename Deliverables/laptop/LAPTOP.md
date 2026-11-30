# Run it on your own CPU

Transcribe Urdu speech to Urdu script and Roman Urdu on an ordinary computer: no GPU, no account, and no internet
after the first run. Everything goes through one script, `laptop.py`.

## Requirements

- Linux x86-64 (the script downloads a prebuilt llama.cpp for Ubuntu; other distributions usually work too)
- Python 3.9 or newer; nothing to `pip install`
- About 4 GB of free RAM (the model peaks near 2.3 GB) and 2 GB of disk for the model files
- `ffmpeg` only if your audio is not plain `.wav` (`sudo apt install ffmpeg`)

## Get the files

```bash
git clone https://github.com/ozalt/urdu-asr
cd urdu-asr/Deliverables/laptop
python3 --version
```

The repo includes 20 unseen test clips in `samples/`, used by the benchmark and the demo's "Unseen test clip" picker.

## First run

The first command you run downloads, once:
- llama.cpp (prebuilt, 23 MB) into `llama.cpp/`
- the Urdu model files from [Hugging Face](https://huggingface.co/zaltahir/qwen3-asr-0.6b-urdu) into `models/`
- for `demo` and `bench`, the original Qwen3-ASR-0.6B (1 GB, from `ggml-org`) for the before/after comparison

Downloads that finished are kept, so a failed run continues where it stopped.

## Transcribe your own audio

```bash
python3 laptop.py demo
```

The browser opens `http://127.0.0.1:8000` (if that port is busy: `python3 laptop.py demo --port 8010`). Allow the
microphone. The page has two tabs:

**Transcribe** (opens first): the everyday tool.
- **Record**: speak Urdu, press Stop.
- **Upload audio or voice note**: any length. For a WhatsApp voice note, save it from the phone (or WhatsApp Web:
  download) and upload the `.opus`/`.ogg` file.
- You get Urdu script and Roman Urdu side by side, with **Copy** and **Save .txt** buttons. Recordings longer than
  30 seconds are cut at pauses and the text appears part by part, with a progress bar.

**Compare with the original model**: the same inputs, but four answers: the original Qwen3-ASR (left to pick the
language, then told Urdu) next to ours (Urdu, Roman Urdu), each with the time it took. Pick an **Unseen test clip** to
also see the human transcript.

Stop with Ctrl+C in the terminal.

**A whole folder at once** (interviews, lectures, a voice-note archive):

```bash
sudo apt install ffmpeg                  # once; needed for .opus, .ogg, .m4a, .mp3 (plain .wav works without it)
python3 laptop.py transcribe ~/voice-notes/
```

Every recording becomes `transcripts/<name>.txt`: Urdu first, then Roman Urdu.

## Benchmark (optional, 10 to 15 minutes)

Plug in the charger (on battery the CPU slows down), close heavy apps, then:

```bash
python3 laptop.py bench
```

It runs the 20 FLEURS test clips (the model never saw them) through:
1. the original model, left to pick the language (it writes Hindi script);
2. the original model, told the language is Urdu;
3. the fine-tuned model in two sizes, Q8_0 and Q4_K_M, writing Urdu script and then Roman Urdu.

For each it prints the word error rate (WER), character error rate (CER) and **real-time factor**: seconds of work per
second of audio, so 0.25 means a 10-second clip is transcribed in 2.5 seconds. Below 1 is faster than real time.
Results are written to `results/` (`summary.md`, per-clip outputs, server logs) and packed into `laptop-results.zip`,
along with the CPU, RAM and OS.

The default is one thread per physical core, usually the fastest; change it with `--threads N`. To mimic a smaller
machine on a bigger one (4 cores, 8 GB):

```bash
lscpu -e=CPU,CORE                         # pick 4 CPUs on 4 different cores (here 0-3)
systemd-run --user --scope -p MemoryMax=8G taskset -c 0-3 python3 laptop.py bench --threads 4
```

### Reference results

Ryzen 5 7600 limited to 4 cores and 8 GB RAM, CPU only (full report: [results/cpu_bench](../../results/cpu_bench/summary.md)):

| Run | WER / CER | Real-time factor | Peak RAM |
| --- | --- | --- | --- |
| Base, told Urdu | 74.9% / 55.8% | 0.30 | 2.5 GB |
| Fine-tuned Q8_0, Urdu | 22.1% / 9.3% | 0.28 | 2.3 GB |
| Fine-tuned Q8_0, Roman Urdu | 30.6% / 12.0% | 0.21 | 2.3 GB |
| Fine-tuned Q4_K_M, Urdu | 23.5% / 9.9% | 0.21 | 2.2 GB |

Your numbers will differ with the CPU. Lower WER/CER is better; Q4_K_M is smaller and a little faster, at a cost of
a few points of WER. Roman Urdu scores worse mainly because it has no fixed spelling ("nahi" / "nahin").

## Troubleshooting

- **`llama-server for ... stopped`**: open `results/server_<name>.log`; the last lines say why (usually out of memory:
  close other apps and re-run).
- **Microphone gives nothing**: check the input device in the system settings (Plasma: Audio volume, Input devices);
  Firefox and Chrome both allow the microphone on `127.0.0.1`.
- **Port already in use**: for the page, `python3 laptop.py demo --port 8010`. The models use ports 8081 to 8083;
  if those are busy, stop the other program or reboot.
- **Download fails**: check the internet once; files that finished downloading are kept, so re-running continues.
