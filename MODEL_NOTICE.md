# Model and third-party notices

The source code in this repository is MIT-licensed, including the hybrid Core ML integration. It is an independent fork of [Bradley Farquharson's cohere-metal](https://github.com/BradleyFarquharson/cohere-metal); the original copyright and license are retained in [LICENSE](https://github.com/Selich/cohere-metal-coreml/blob/main/LICENSE).

**The model is separate from this code.** [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), developed by Cohere and Cohere Labs, is released under [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The model weights and tokenizer are not included in the Git repository. The structural test fixture contains only an exported tensor index/configuration (shape, offsets and metadata), with synthetic vocabulary data constructed by the tests; no model weight bytes are distributed. The exporters derive local inference artifacts from those weights: FP16/FP32 conversion, folded/concatenated projections and omitted timestamp heads in the Metal export, and a masked, fixed-bucket Core ML encoder representation. The Metal decoder is quantized in memory at runtime. The benchmark used model revision `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8`.

When redistributing the downloaded model or its converted artifacts, include the Apache 2.0 license, retain applicable source attribution/NOTICE material, and describe modifications. The MIT code license does not replace the model's license. Export-time Python packages have their own licenses; if you bundle them, review their distribution requirements separately.

This independent project is not sponsored, endorsed by, or affiliated with Cohere or Apple. Names of models and hardware identify their origin and compatibility; no trademark rights are granted by the code or model license.

Benchmark dataset: LibriSpeech ASR corpus, © 2014 Vassil Panayotov, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [OpenSLR 12](https://www.openslr.org/12). Benchmark receipts contain locally generated transcripts and timing measurements; no audio or model weights are committed.
