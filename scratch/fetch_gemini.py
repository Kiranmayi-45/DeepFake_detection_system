import requests

urls = [
    "https://gemini.google.com/share/f40955751554",
    "https://gemini.google.com/share/a4cb5817c6c6",
    "https://gemini.google.com/share/8b6f61331f62"
]

header = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

for i, url in enumerate(urls):
    try:
        print(f"Fetching {url}...")
        r = requests.get(url, headers=header, timeout=10)
        with open(f"scratch/gemini_share_{i}.html", "w", encoding="utf-8") as f:
            f.write(r.text)
        print(f"Saved to scratch/gemini_share_{i}.html")
    except Exception as e:
        print(f"Failed to fetch {url}: {e}")
