---
license: cc-by-nc-sa-4.0
language:
- hi
- en
base_model: SparkAudio/Spark-TTS-0.5B
thumbnail: https://huggingface.co/alpha-ai/LetsVoice-Hinglish-TTS-0.5B/resolve/main/cover.png
pipeline_tag: text-to-speech
tags:
- hinglish
- hindi
- romanized-hindi
- code-mixing
- text-to-speech
- indic
- letsvoice
datasets:
- ai4bharat/Rasa
---

# LetsVoice Hinglish TTS 0.5B

![LetsVoice Hinglish](cover.png)

**Type Hindi the way you text. Hear it the way it's spoken.**

A 0.5-billion-parameter voice model from **Alpha AI** for **LetsVoice** that reads Hindi in whichever script you type it:

| You type | It reads |
|---|---|
| `kal meeting 5 baje hai, late mat hona` | Roman Hinglish, chat style |
| `कल मीटिंग पाँच बजे है` | Devanagari |
| `आज office में meeting है` | Both scripts mixed |

It comes with four voices, and with **[Hinglish TTS Bench](https://huggingface.co/datasets/alpha-ai/Hinglish-TTS-Bench)**, an open 300-sentence test of how well voice models handle the way India actually types.

## Made on an ordinary laptop

No cluster and no cloud GPUs. Everything here, from data preparation to training and the full benchmark, ran in one evening on a mid-range gaming laptop of the kind many students and developers already own:

| | |
|---|---|
| GPU | NVIDIA RTX 3060 Laptop, **6 GB** VRAM, 80 W |
| CPU | Intel Core i7-11800H |
| RAM | 32 GB |
| OS | Windows 11 |
| GPU time | about 80 minutes of training, plus about 50 minutes of audio encoding |

The point is that useful Indic speech research does not need a data centre. If this laptop can do it, so can yours.

## Results on Hinglish TTS Bench v0.1

Character error rate (lower is better). Each model reads all 300 sentences once, with its voices taking turns. Qwen3-ASR-1.7B transcribes the audio, and both the transcript and the expected words are turned into the same loose Roman spelling before comparing, so the recogniser's choice of script does not count against anyone.

| Model | All 300 | Roman chat | Devanagari + English | Mixed script | Numbers & dates | Brands & acronyms | Indian English |
|---|---|---|---|---|---|---|---|
| **LetsVoice Hinglish TTS 0.5B** (this model) | **10.9%** | **4.5%** | 3.5% | **6.3%** | 33.0% | **15.8%** | **2.1%** |
| Kokoro-82M (Hindi voices) | 28.8% | 42.3% | **1.5%** | 36.0% | **29.9%** | 42.1% | 21.3% |

- The gain is where we aimed it: Hindi typed in Roman letters, mixed scripts, and English words inside Hindi.
- **Numbers are the weak spot.** Digits such as PIN codes, phone numbers and prices are often misread; write numbers out in words for now.
- In pure Devanagari, Kokoro is slightly better.
- By voice: riya_narrator 8.7%, arjun_narrator 11.4%, riya 11.5%, arjun 11.9%.
- Automatic scores show whether the words come through, not how natural the voice sounds. No listening test has been run yet. Differences of a point or two are within the recogniser's own noise.

## Type it any way: script consistency

We took the 50 Devanagari-with-English sentences from the bench and wrote each one three ways: Devanagari, Roman and mixed (`script_triplets_v0.1.jsonl`). Each model read all three, plus the Devanagari version a second time. That second take is the floor: how much the audio changes just from running the model again.

| Model (50 sentences) | Devanagari | Roman | Mixed | Script gap | Drift | Floor | Drift ÷ floor |
|---|---|---|---|---|---|---|---|
| **LetsVoice Hinglish TTS 0.5B** (riya) | 3.1% | 3.9% | 2.9% | 5.5 pts | 42.1 | 38.5 | 1.09 |
| Kokoro-82M (hf_alpha) | 1.5% | 36.2% | 39.1% | 42.1 pts | 49.6 | 3.8 | 13.20 |

- **Script gap** is the error of a sentence's worst spelling minus its best, averaged. Ours is 5.5 points; Kokoro's is 42.1, because it reads Roman Hindi as English.
- **Drift** is the average distance between DTW-aligned MFCC frames of the three spellings. **Drift ÷ floor** of 1.09 means that for our model, switching script changes the audio only slightly more than re-running it. Kokoro's ratio is 13.2.
- Kokoro still reads pure Devanagari more accurately (1.5% vs 3.1%).
- Our model samples, so its floor is high: two takes of the same text differ noticeably. Raw drift and floor values are only roughly comparable across models, because the voices differ.

## Voices

Four voices from two studio speakers, each in two registers:

| Voice | Speaker | Register |
|---|---|---|
| `riya` | Female | Conversational: assistant prompts, chat, everyday speech |
| `riya_narrator` | Female | Narration: news, books, articles |
| `arjun` | Male | Conversational |
| `arjun_narrator` | Male | Narration |

The names are fictional. The recordings come from the two professional speakers in AI4Bharat's Rasa corpus (CC-BY-4.0).

## Use

Start the text with the voice name and a colon: `riya: kal milte hain`.

The model uses Spark-TTS's BiCodec audio codec and keeps the Spark-TTS folder layout (`LLM/`, `BiCodec/`, `wav2vec2-large-xlsr-53/`), so tools that load Spark-TTS-0.5B can load it. With a local OpenAI-compatible speech server that supports Spark-TTS:

```python
import requests
r = requests.post("http://localhost:<port>/v1/audio/speech",
                  json={"model": "alpha-ai/LetsVoice-Hinglish-TTS-0.5B",
                        "input": "riya: kal meeting 5 baje hai, late mat hona",
                        "response_format": "wav"})
open("out.wav", "wb").write(r.content)
```

The [Spark-TTS](https://github.com/SparkAudio/Spark-TTS) inference code works too. Use the prompt `<|task_tts|><|start_content|>riya: …<|end_content|><|start_global_token|>` and let the model generate the global and semantic tokens.

## How it was made

- **Base:** Spark-TTS-0.5B (Qwen2.5-0.5B language model + BiCodec), fully fine-tuned, not LoRA.
- **Data:** 19.6 hours from the Hindi part of [AI4Bharat Rasa](https://huggingface.co/datasets/ai4bharat/Rasa): 15,903 clips of 1–15 s.
  - Conversational voices: Rasa's conversation, assistant, digital and proper-noun styles.
  - Narrator voices: news, book and up to 1 hour of Wikipedia readings.
- **The Hinglish trick:** every clip keeps its recorded audio, but its transcript is shown in one of three spellings:
  - 44%: the original Devanagari.
  - 40%: casual Roman Hinglish, from a rule-based converter we wrote. It drops schwas (*kal*, not *kala*), uses everyday spellings for 60 common words (*hai*, *nahi*, *kya*), writes about 170 English loanwords the English way (*meeting*, *office*), and varies spellings at random as people do (*aaj*/*aj*, *wala*/*vala*).
  - 15%: a word-by-word mix of the two.

  The model learns that all three spellings sound the same.
- **Training:** full fine-tune in two stages on a single **6 GB RTX 3060 laptop GPU**: 323 steps on all 15,903 clips (learning rate 2e-4), then 700 steps on a 10,400-clip subset (learning rate 1.2e-4, cosine). Batch 8 throughout, about 8,200 clips seen in all, about 80 minutes of GPU time plus audio encoding. The first stage was stopped early because the laptop throttled; the second started from its weights.

## Limits, stated plainly

- **Licence: CC-BY-NC-SA-4.0, non-commercial,** inherited from Spark-TTS-0.5B. This is a research and demonstration release.
- One evening of training on about 20 hours of speech. Expect occasional mispronounced rare words, odd prosody on long sentences and the odd artefact.
- Numbers and symbols (₹, %, dates) are read as the model guesses, not through a proper text normaliser. Spell them out for best results.
- Indian English works only as far as Spark's English and our Hindi speakers carry it; see the `indian_english` score above.
- Automatic scores measure intelligibility, not naturalness. No listening test has been run yet.
- Do not use it to imitate real people. The voices belong to the Rasa speakers, used under CC-BY-4.0.

## Extend this research

Every choice here was one reasonable option among many, made to fit one evening and one laptop. None of them is the answer. We'd be glad to see people take it further:

- **Other base models.** We used Spark-TTS-0.5B. The same recipe (keep the audio, vary the spelling of the transcript) should work for any text-to-speech model that reads text tokens, including ones with commercial-friendly licences.
- **Other languages.** The converter and the benchmark are for Hindi, but the problem is not. Tamil, Telugu, Bengali, Marathi, Gujarati, Punjabi and others are typed in Roman script every day. AI4Bharat's Rasa and IndicVoices-R cover many of them.
- **More data and more voices.** We used two speakers and about 20 hours. More speakers, more hours and more speaking styles should all help.
- **Better scoring.** A different speech recogniser, listening tests with native speakers, and naturalness scores alongside intelligibility.
- **A bigger bench.** New categories, other languages, harder sentences. Please send them in.

The benchmark (CC-BY-4.0), the evaluation script and the Roman Hinglish converter are open. If you run a model on Hinglish TTS Bench, tell us and we'll add it to the leaderboard.

## Credits

- AI4Bharat for the Rasa corpus (CC-BY-4.0).
- SparkAudio for Spark-TTS.
- Qwen for the speech recogniser used in scoring.
- Unsloth for the fine-tuning and serving tools.

Built by **Alpha AI** for **LetsVoice**.
