# MIB Doc Challenge solution

Offline hybrid PDF/OCR pipeline for the 8090 MIB document challenge.

## Design

- Reads visible vector text from PDF spans while excluding white/off-page text and low-opacity watermarks.
- Renders flattened pages and runs a bundled RapidOCR ONNX model.
- Retries only receipt pages whose normal OCR omitted the fee status at a higher resolution.
- Removes barcode commands, fake answer keys, and sample-stamp watermarks before parsing.
- Builds source-ranked evidence from intake forms, biometrics, sponsor letters, registry extracts, receipts, and signed notes.
- Applies deterministic adjudication with conservative review handling and calibrated confidence.
- Uses a 1.8 MiB offline OpenCV random-forest quality gate for sparse three- and four-page packets. The gate consumes rendered page geometry, colour/blur statistics, and document-type metadata—never case IDs or field text—and can only send an uncertain case to review.
- Includes regression tests for adversarial text filtering, page typing, damaged OCR parsing (including split risk flags), and evidence resolution.

## Public-training result

Using the challenge evaluator against all 1,000 public training PDFs, this version scores **131.13 / 150**: 69.85 adjudication, 44.04 field extraction, and 17.24 calibration points. It has one public-training false approval; private-test performance will depend on how closely its sparse-packet visual patterns match the public generator.

## Official interface

```bash
docker build -t mib-submission .
docker run --rm --network none \
  --mount type=bind,src="$PWD/data/train",dst=/input,readonly \
  --mount type=bind,src="/tmp/mib-output",dst=/output \
  mib-submission /input /output/predictions.jsonl
```

The image accepts exactly two arguments: the input PDF directory and requested output path.

## Tests

With the pinned dependencies installed:

```bash
python -m unittest discover -v -s tests -p 'test_*.py'
```
