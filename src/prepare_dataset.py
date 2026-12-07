"""Rebuild the exact study input from the two public corpus archives."""
import argparse
import csv
import email
import email.policy
import hashlib
import io
import json
import re
import tarfile
import unicodedata
from pathlib import Path
from urllib.request import urlopen

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
CORPUS = "https://spamassassin.apache.org/old/publiccorpus/"
ARCHIVES = {
    "ham": ("20030228_easy_ham.tar.bz2", "2b7b65904bcfcc31d2b5f51946f2d261370b257402cbbd62930b46ab83367438"),
    "spam": ("20030228_spam.tar.bz2", "c08debc32413804949a866be45ef78195cec2cbafd1da744ed76cdb860589743"),
}


def body_text(part):
    payload = part.get_payload(decode=True) or b""
    try:
        body = payload.decode(part.get_content_charset() or "utf-8", errors="replace")
    except LookupError:
        body = payload.decode("utf-8", errors="replace")
    if part.get_content_type() == "text/plain":
        return body

    complete = re.sub(r"<[A-Za-z/][^<>]*\Z", "", body)
    if complete != body:
        # A truncated HTML tail can swallow an earlier unterminated entity.
        body = re.sub(r"&#(\d+)(?=[A-Za-z])", r"&#\1;", complete)
    soup = BeautifulSoup(body, "html.parser")
    for node in soup(["script", "style"]):
        node.decompose()
    return soup.get_text(" ", strip=True)


def message_text(raw):
    message = email.message_from_bytes(raw, policy=email.policy.default)
    bodies = {"text/plain": [], "text/html": []}
    for part in message.walk():
        mime = part.get_content_type()
        if mime in bodies and part.get_content_disposition() != "attachment":
            bodies[mime].append(body_text(part))
    subject = str(message["Subject"] or "")
    body = " ".join(bodies["text/plain"] or bodies["text/html"])
    return " ".join(unicodedata.normalize("NFKC", f"{subject} {body}").split())


def prepare(archives_dir=None):
    manifest = json.loads((ROOT / "reference/run_manifest.json").read_text(encoding="utf-8"))
    corpus_ids = set(manifest["train_ids"] + manifest["test_ids"])
    rows = {}
    for label, (filename, expected_hash) in ARCHIVES.items():
        if archives_dir is not None:
            archive_bytes = (archives_dir / filename).read_bytes()
        else:
            with urlopen(CORPUS + filename, timeout=60) as response:
                archive_bytes = response.read()
        if hashlib.sha256(archive_bytes).hexdigest() != expected_hash:
            raise ValueError(f"Source checksum mismatch for {filename}")
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:bz2") as archive:
            for member in archive:
                identifier = f"{label}_{Path(member.name).name}"
                if member.isfile() and identifier in corpus_ids:
                    with archive.extractfile(member) as stream:
                        rows[identifier] = (identifier, message_text(stream.read()), label)
    if rows.keys() != corpus_ids:
        raise ValueError(f"Missing {len(corpus_ids - rows.keys())} study messages")

    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["id", "text", "label"])
    writer.writerows(rows[key] for key in sorted(rows))
    content = buffer.getvalue().encode("utf-8")
    if hashlib.sha256(content).hexdigest() != manifest["data_sha256"]:
        raise ValueError("Prepared CSV does not match the archived study checksum")
    target = ROOT / "data/private/emails.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    print(f"Prepared {len(rows):,} emails; study CSV checksum verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives-dir", type=Path, help="Use local copies of the Apache archives.")
    prepare(parser.parse_args().archives_dir)
