# Binary Hamming + Int8 Rescore Vector Retrieval Benchmark

Clean, standalone C + Python reproduction benchmark accompanying SpecStream's engineering paper:
**"Millisecond semantic retrieval over 47 million Wikipedia paragraphs in 6 GB of RAM"**
Canonical paper: https://specstream.ai/blog/millisecond-semantic-retrieval-47m-wikipedia-6gb-ram

## What this benchmark demonstrates

At 47,018,430 paragraphs x 1,024 dimensions (`BAAI/bge-m3`, from `Upstash/wikipedia-2024-06-bge-m3`):
- Raw `float32`: 192.59 GB (179.36 GiB)
- Stage 1 binary sign bits (`128 B/vec`, 16 x `uint64_t` little-endian): **6.018 GB (5.605 GiB)**, 32x RAM compression, `mlock()` pinned in RAM
- Stage 2 scalar `int8` (`1,024 B/vec`, `clip(round(v * 127), -127, 127)`): **48.147 GB (44.840 GiB)**, `mmap()` on local NVMe, read only for the top `cand` Hamming candidates (default 3,000 = 3.07 MB read per query)

## Build and run

```bash
make
python3 bench.py --n 1000000 --dim 1024 --cand 3000 --k 10 --queries 20
```

Set `--n` to match available RAM (1,000,000 vectors = 128 MB binary + 1 GB int8; 10,000,000 vectors = 1.28 GB binary + 10 GB int8).

## More from SpecStream

- Live benchmark results: [specstream.ai/benchmarks](https://specstream.ai/benchmarks)
- Index of 15 public web search and extraction benchmarks: [awesome-web-search-benchmarks](https://github.com/Specstreamai/awesome-web-search-benchmarks)
- Live web search API, $1 per 1,000 fast searches: [specstream.ai/search-api](https://specstream.ai/search-api)

## Related data and plans

* Side by side: [SerpApi alternative](https://specstream.ai/alternatives/serpapi), [Exa alternative](https://specstream.ai/alternatives/exa), [Tavily alternative](https://specstream.ai/alternatives/tavily), [Firecrawl alternative](https://specstream.ai/alternatives/firecrawl)
* Open samples with DOIs: [SpecStream tools](https://zenodo.org/records/23904369) and [Open Web Authority 100K](https://zenodo.org/records/24798026)
* API reference, quickstarts and the MCP server: [specstream.ai/docs](https://specstream.ai/docs)
* Every request ready to run in Postman: [SpecStream API collection](https://www.postman.com/specstream-9463290/specstream/collection/b1o0cmn/specstream-api)
* Ready datasets searched in plain words: [dataset finder](https://specstream.ai/tools/dataset-finder)
* Current offers: [specstream.ai/deals](https://specstream.ai/deals)
* Monthly plans: Starter $49, Growth $199 and Scale $499, each fee paid back as API credit; Enterprise from $2,500 a month. Every new account starts with $2 of credit, no card: [specstream.ai/pricing](https://specstream.ai/pricing)

## License

MIT
