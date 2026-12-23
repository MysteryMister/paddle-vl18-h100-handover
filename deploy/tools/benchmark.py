"""Measure single-document latency or sustained page throughput through LiteLLM."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import mimetypes
import os
from pathlib import Path
import re
from statistics import median, quantiles
from threading import Event, Thread
from time import perf_counter

import httpx


METRICS = (
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:generation_tokens_total",
    "vllm:prompt_tokens_total",
    "vllm:num_preemptions_total",
)
REASON_LABEL = re.compile(r'(?:\{|,)finished_reason="([^"]*)"')
PAGE_SUFFIXES = {".png", ".jpeg", ".jpg"}


def positive_int(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("must be at least one")
    return count


def request(client, url, path, expected_pages):
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    t0 = perf_counter()
    with path.open("rb") as file:
        response = client.post(
            url,
            data={"model": "paddleocr-vl-1.8", "table_format": "html"},
            files={"file": (f"input{path.suffix.lower()}", file, mime)},
        )
        response.raise_for_status()
        payload = response.json()
    pages = payload.get("pages", [])
    if expected_pages is not None and len(pages) != expected_pages:
        raise ValueError(f"OCR returned {len(pages)} pages; expected {expected_pages}")
    if not pages or not isinstance(pages, list):
        raise ValueError("OCR response contains no pages")
    if [page["index"] for page in pages] != list(range(len(pages))):
        raise ValueError("OCR response page indexes are incomplete or out of order")
    return {
        "seconds": perf_counter() - t0,
        "pages": len(pages),
        "markdown_chars": sum(len(page.get("markdown") or "") for page in pages),
    }


def scrape(client, metrics_url):
    response = client.get(metrics_url, timeout=2.0)
    response.raise_for_status()
    counters = defaultdict(float)
    reasons = defaultdict(float)
    for line in response.text.splitlines():
        if line.startswith("#") or not line:
            continue
        labeled, sep, value = line.rpartition(" ")
        if not sep:
            continue
        name = labeled.split("{", 1)[0]
        if name in METRICS:
            counters[name] += float(value)
        elif name == "vllm:request_success_total" and (match := REASON_LABEL.search(labeled)):
            reasons[match.group(1)] += float(value)
    return dict(counters), dict(reasons)


def pdf_trial(client, args):
    if args.metrics_url is None:
        return request(client, args.url, args.input, args.expect_pages)

    stop = Event()
    observations = []
    with httpx.Client(trust_env=False) as monitor:
        before_counters, before_reasons = scrape(monitor, args.metrics_url)

        def sample():
            while not stop.is_set():
                try:
                    observations.append((perf_counter(), *scrape(monitor, args.metrics_url)))
                except httpx.HTTPError:
                    pass
                stop.wait(0.25)

        timer = Thread(target=sample)
        start = perf_counter()
        timer.start()
        try:
            result = request(client, args.url, args.input, args.expect_pages)
            end = perf_counter()
        finally:
            stop.set()
            timer.join()
        after_counters, after_reasons = scrape(monitor, args.metrics_url)

    finished = {
        reason: round(count - before_reasons.get(reason, 0))
        for reason, count in after_reasons.items()
        if count > before_reasons.get(reason, 0)
    }
    result["vllm_finishes"] = finished
    result["vllm_output_tokens"] = round(
        after_counters.get("vllm:generation_tokens_total", 0)
        - before_counters.get("vllm:generation_tokens_total", 0)
    )
    result["peak_active_sampled"] = round(max(
        (counter.get("vllm:num_requests_running", 0) for _, counter, _ in observations),
        default=0,
    ))
    result["peak_waiting_sampled"] = round(max(
        (counter.get("vllm:num_requests_waiting", 0) for _, counter, _ in observations),
        default=0,
    ))
    total_normal = after_reasons.get("stop", 0)
    first_after_last_normal = next(
        (timestamp for timestamp, _, reasons in observations
         if start <= timestamp <= end and reasons.get("stop", 0) >= total_normal),
        None,
    )
    result["tail_after_last_normal_sample_s"] = (
        round(end - first_after_last_normal, 3)
        if finished.get("stop", 0) and first_after_last_normal is not None else None
    )
    result["metric_samples"] = len(observations)
    return result


def percentile_95(values):
    if len(values) == 1:
        return values[0]
    return quantiles(values, n=20, method="inclusive")[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://litellm:4000/v1/ocr")
    sub = parser.add_subparsers(dest="workload", required=True)
    pdf = sub.add_parser("pdf")
    pdf.add_argument("input", type=Path)
    pdf.add_argument("--expect-pages", type=positive_int, required=True)
    pdf.add_argument("--trials", type=positive_int, default=3)
    pdf.add_argument("--warmups", type=int, default=1)
    pdf.add_argument("--metrics-url", default="http://127.0.0.1:8118/metrics")
    pdf.add_argument("--without-metrics", action="store_const", const=None, dest="metrics_url")
    pages = sub.add_parser("pages")
    pages.add_argument("directory", type=Path)
    pages.add_argument("--concurrency", type=positive_int, default=16)
    args = parser.parse_args()
    key = os.environ.get("LITELLM_MASTER_KEY")
    if not key:
        parser.error("set LITELLM_MASTER_KEY in the process environment")

    workers = args.concurrency if args.workload == "pages" else 1
    with httpx.Client(
        headers={"Authorization": f"Bearer {key}"},
        timeout=650,
        trust_env=False,
        limits=httpx.Limits(max_connections=workers, max_keepalive_connections=workers),
    ) as client:
        if args.workload == "pdf":
            if args.warmups < 0:
                parser.error("--warmups must be nonnegative")
            for _ in range(args.warmups):
                request(client, args.url, args.input, args.expect_pages)
            trials = [pdf_trial(client, args) for _ in range(args.trials)]
            summary = {
                "trials": trials,
                "median_document_s": median(row["seconds"] for row in trials),
            }
        else:
            files = sorted(path for path in args.directory.iterdir()
                           if path.is_file() and path.suffix.lower() in PAGE_SUFFIXES)
            if not files:
                parser.error("directory must contain pre-rendered PNG or JPEG pages")
            request(client, args.url, files[0], 1)
            start = perf_counter()
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(lambda path: request(client, args.url, path, 1), files))
            elapsed = perf_counter() - start
            summary = {
                "pages": len(results),
                "page_request_concurrency": workers,
                "seconds": elapsed,
                "pages_per_second": len(results) / elapsed,
                "page_latency_p50_s": median(row["seconds"] for row in results),
                "page_latency_p95_s": percentile_95([row["seconds"] for row in results]),
            }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
