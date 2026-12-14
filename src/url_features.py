import re
from urllib.parse import urlparse
import pandas as pd

SUSPICIOUS_WORDS = (
    "login", "verify", "update", "secure", "account",
    "bank", "paypal", "signin", "confirm", "wallet",
)
IP_PATTERN = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


def extract_url_features(urls: list[str] | pd.Series) -> pd.DataFrame:
    """Convert raw URL strings into tabular features for ColumnTransformer."""
    rows = []
    for raw in urls:
        u = str(raw).strip()
        parsed = urlparse(u if "://" in u else f"http://{u}")
        host = parsed.netloc.lower().split(":")[0]
        path = parsed.path.lower()
        parts = [p for p in host.split(".") if p]

        rows.append({
            "url_length": len(u),
            "host_length": len(host),
            "path_length": len(path),
            "num_dots": u.count("."),
            "num_hyphens": u.count("-"),
            "num_at": u.count("@"),
            "num_digits": sum(c.isdigit() for c in u),
            "is_https": int(parsed.scheme.lower() == "https"),
            "has_ip": int(bool(IP_PATTERN.match(host))),
            "subdomain_count": max(len(parts) - 2, 0),
            "suspicious_kw_count": sum(w in u.lower() for w in SUSPICIOUS_WORDS),
            "tld": parts[-1] if parts else "unknown",
        })
    return pd.DataFrame(rows)
