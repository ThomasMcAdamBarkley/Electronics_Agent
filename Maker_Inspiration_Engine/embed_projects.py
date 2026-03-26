from sentence_transformers import SentenceTransformer

import os
import re
import logging
from typing import Any

from bs4 import BeautifulSoup
from datasets import load_dataset
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    PayloadSchemaType,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
COLLECTION = os.getenv("COLLECTION_NAME", "hackaday_projects")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "100"))
VECTOR_SIZE = 384
HF_DATASET = "nick007x/hackaday-posts"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Static maker-parts lookup for entity extraction (slug → canonical)
# ---------------------------------------------------------------------------
PART_CANONICAL: dict[str, str] = {
    "arduino": "Arduino",
    "arduino-uno": "Arduino Uno",
    "arduino-nano": "Arduino Nano",
    "arduino-mega": "Arduino Mega",
    "raspberry-pi": "Raspberry Pi",
    "raspberry-pi-pico": "Raspberry Pi Pico",
    "esp8266": "ESP8266",
    "esp32": "ESP32",
    "attiny": "ATtiny",
    "atmega": "ATmega",
    "stm32": "STM32",
    "servo": "Servo",
    "servo-motor": "Servo Motor",
    "stepper-motor": "Stepper Motor",
    "dc-motor": "DC Motor",
    "l298n": "L298N",
    "a4988": "A4988",
    "nema17": "NEMA 17",
    "hc-sr04": "HC-SR04",
    "pir": "PIR Sensor",
    "dht11": "DHT11",
    "dht22": "DHT22",
    "bme280": "BME280",
    "mpu6050": "MPU-6050",
    "nrf24l01": "nRF24L01",
    "rfid": "RFID",
    "rc522": "RC522",
    "ir-sensor": "IR Sensor",
    "relay": "Relay Module",
    "oled": "OLED Display",
    "lcd": "LCD",
    "i2c": "I2C",
    "spi": "SPI",
    "uart": "UART",
    "lipo": "LiPo Battery",
    "18650": "18650 Cell",
    "mosfet": "MOSFET",
    "transistor": "Transistor",
    "shift-register": "Shift Register",
    "74hc595": "74HC595",
    "ws2812": "WS2812",
    "neopixel": "NeoPixel",
    "ws2812b": "WS2812B",
    "3d-printing": "3D Printing",
    "cnc": "CNC",
    "laser-cutter": "Laser Cutter",
}

# Build a regex that matches any canonical name (word-boundary aware)
_PART_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(v) for v in PART_CANONICAL.values()) + r")\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def strip_html(raw: str) -> str:
    """Remove HTML tags and decode entities; collapse whitespace."""
    if not raw:
        return ""
    text = BeautifulSoup(raw, "html.parser").get_text(separator=" ")
    return re.sub(r"\s+", " ", text).strip()


def normalise_list_field(value: Any) -> list[str]:
    """Dataset list fields may be list[str], a comma string, or None."""
    if isinstance(value, list):
        return [str(v).strip() for v in value if v]
    if isinstance(value, str) and value:
        return [v.strip() for v in value.split(",") if v.strip()]
    return []


def extract_part_names(tags: list[str], text: str) -> list[str]:
    """
    Two-pass entity extraction:
      1. Tag-list pass  — slug → canonical map.
      2. Regex pass     — scan stripped text for canonical part names.
    Returns a deduplicated, sorted list for deterministic JOIN keys.
    """
    found: set[str] = set()

    # Pass 1: tags
    for tag in tags:
        slug = tag.lower().strip()
        if slug in PART_CANONICAL:
            found.add(PART_CANONICAL[slug])

    # Pass 2: text
    for match in _PART_PATTERN.finditer(text):
        found.add(match.group(0).title())  # normalise casing

    return sorted(found)


def ensure_collection(client: QdrantClient) -> None:
    existing = {c.name for c in client.get_collections().collections}
    if COLLECTION in existing:
        log.info("Collection '%s' already exists — skipping creation.", COLLECTION)
        return

    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        on_disk_payload=True,  # keeps RAM usage low on HAL (CPU-only)
    )
    # Create payload indexes for the fields used in metadata filters
    for field, schema in [
        ("tags", PayloadSchemaType.KEYWORD),
        ("categories", PayloadSchemaType.KEYWORD),
        ("part_names", PayloadSchemaType.KEYWORD),
    ]:
        client.create_payload_index(
            collection_name=COLLECTION,
            field_name=field,
            field_schema=schema,
        )
    log.info("Collection '%s' created with payload indexes.", COLLECTION)


def build_text_for_embedding(title: str, content: str) -> str:
    """Concatenate title + content with a separator so the embedding captures both."""
    return f"{title} [SEP] {content[:2000]}"  # cap content to ~500 tokens


# ---------------------------------------------------------------------------
# Main ingestion pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    log.info("Loading model: all-MiniLM-L6-v2")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    log.info("Connecting to Qdrant at %s", QDRANT_URL)
    client = QdrantClient(url=QDRANT_URL, timeout=60)
    ensure_collection(client)

    log.info("Loading dataset: %s", HF_DATASET)
    # streaming=True avoids downloading the full dataset into RAM at once
    dataset = load_dataset(HF_DATASET, split="train", streaming=True)

    batch_texts: list[str] = []
    batch_meta: list[dict] = []
    total_upserted = 0

    def flush_batch(texts: list[str], metas: list[dict]) -> None:
        nonlocal total_upserted
        vectors = model.encode(texts, batch_size=32, show_progress_bar=False)
        points = [
            PointStruct(
                id=meta["_id"],
                vector=vec.tolist(),
                payload={k: v for k, v in meta.items() if k != "_id"},
            )
            for vec, meta in zip(vectors, metas)
        ]
        client.upsert(collection_name=COLLECTION, points=points, wait=False)
        total_upserted += len(points)
        log.info("Upserted %d points (total: %d)", len(points), total_upserted)

    for idx, row in enumerate(dataset):
        title = str(row.get("title") or "").strip()
        raw_content = row.get("content") or ""
        clean_content = strip_html(raw_content)
        tags = normalise_list_field(row.get("tags"))
        categories = normalise_list_field(row.get("categories"))
        url = str(row.get("url") or row.get("link") or "")
        pub_date = str(row.get("date") or row.get("pub_date") or "")

        part_names = extract_part_names(tags, clean_content)

        embed_text = build_text_for_embedding(title, clean_content)
        batch_texts.append(embed_text)
        batch_meta.append(
            {
                "_id": idx,          # stable integer ID
                "title": title,
                "url": url,
                "tags": tags,
                "categories": categories,
                "part_names": part_names,
                "pub_date": pub_date,
                "content_snippet": clean_content[:500],
            }
        )

        if len(batch_texts) >= BATCH_SIZE:
            flush_batch(batch_texts, batch_meta)
            batch_texts.clear()
            batch_meta.clear()

    # Flush remainder
    if batch_texts:
        flush_batch(batch_texts, batch_meta)

    log.info("Ingestion complete. Total points in collection: %d", total_upserted)


if __name__ == "__main__":
    main()
