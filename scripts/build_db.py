"""Build data/store.db (SQLite) from the Superstore CSV in data/raw/.

Run from the project root, after scripts/download_data.sh:
    python scripts/build_db.py

The CSV has one row per order line. It is split into 4 related tables:

    customers   (customer_id PK, customer_name, segment)
    products    (product_key PK, product_id, product_name, category, sub_category)
    orders      (order_id PK, order_date, ship_date, ship_mode, customer_id FK,
                 country, city, state, postal_code, region)
    order_items (row_id PK, order_id FK, product_key FK, sales, quantity, discount, profit)

Why product_key: in the CSV, 32 product IDs are used for two different products
(e.g. FUR-BO-10002213 is both a bookcase and a library shelf). So products gets a new
integer key, one row per (product_id, product_name) pair, and order_items points to it.
"""

import csv
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import DB_PATH, RAW_DATA_DIR  # noqa: E402

SCHEMA = """
CREATE TABLE customers (
    customer_id   TEXT PRIMARY KEY,
    customer_name TEXT NOT NULL,
    segment       TEXT NOT NULL
);
CREATE TABLE products (
    product_key   INTEGER PRIMARY KEY,
    product_id    TEXT NOT NULL,
    product_name  TEXT NOT NULL,
    category      TEXT NOT NULL,
    sub_category  TEXT NOT NULL
);
CREATE TABLE orders (
    order_id      TEXT PRIMARY KEY,
    order_date    TEXT NOT NULL,
    ship_date     TEXT NOT NULL,
    ship_mode     TEXT NOT NULL,
    customer_id   TEXT NOT NULL REFERENCES customers(customer_id),
    country       TEXT NOT NULL,
    city          TEXT NOT NULL,
    state         TEXT NOT NULL,
    postal_code   TEXT,
    region        TEXT NOT NULL
);
CREATE TABLE order_items (
    row_id        INTEGER PRIMARY KEY,
    order_id      TEXT NOT NULL REFERENCES orders(order_id),
    product_key   INTEGER NOT NULL REFERENCES products(product_key),
    sales         REAL NOT NULL,
    quantity      INTEGER NOT NULL,
    discount      REAL NOT NULL,
    profit        REAL NOT NULL
);
"""


def find_csv() -> Path:
    """Return the CSV file in data/raw/ (its name can change between dataset versions)."""
    files = sorted(RAW_DATA_DIR.rglob("*.csv"))
    if not files:
        sys.exit(f"No .csv file found in {RAW_DATA_DIR}. Run: bash scripts/download_data.sh")
    if len(files) > 1:
        print(f"Several CSV files found, using the first one: {[f.name for f in files]}")
    return files[0]


def read_rows(path: Path) -> list[dict]:
    """Read the CSV as a list of dicts. Try UTF-8 first, then latin-1."""
    for encoding in ("utf-8", "latin-1"):
        try:
            with path.open(encoding=encoding, newline="") as f:
                rows = list(csv.DictReader(f))
            print(f"Read {len(rows)} rows from {path.name} ({encoding})")
            return rows
        except UnicodeDecodeError:
            print(f"{path.name} is not {encoding}, trying the next encoding")
    sys.exit(f"Could not read {path}")


def iso_date(text: str) -> str:
    """'11/8/2016' (month/day/year) -> '2016-11-08'."""
    return datetime.strptime(text.strip(), "%m/%d/%Y").strftime("%Y-%m-%d")


def split_tables(rows: list[dict]) -> dict[str, list[tuple]]:
    """Split the CSV rows into the rows of the 4 tables."""
    customers, orders, products, items = {}, {}, {}, []
    for row in rows:
        customers.setdefault(row["Customer ID"], (
            row["Customer ID"], row["Customer Name"], row["Segment"]))
        orders.setdefault(row["Order ID"], (
            row["Order ID"], iso_date(row["Order Date"]), iso_date(row["Ship Date"]),
            row["Ship Mode"], row["Customer ID"], row["Country"], row["City"], row["State"],
            row["Postal Code"], row["Region"]))
        # One product per (product_id, product_name) pair; the key is 1, 2, 3, ...
        pair = (row["Product ID"], row["Product Name"])
        if pair not in products:
            products[pair] = (len(products) + 1, row["Product ID"], row["Product Name"],
                              row["Category"], row["Sub-Category"])
        items.append((int(row["Row ID"]), row["Order ID"], products[pair][0], float(row["Sales"]),
                      int(row["Quantity"]), float(row["Discount"]), float(row["Profit"])))
    return {"customers": list(customers.values()), "orders": list(orders.values()),
            "products": list(products.values()), "order_items": items}


def report_shared_product_ids(products: list[tuple]) -> None:
    """Tell the user which product IDs have more than one name."""
    names = {}
    for _, product_id, product_name, _, _ in products:
        names.setdefault(product_id, []).append(product_name)
    shared = {pid: n for pid, n in names.items() if len(n) > 1}
    if shared:
        print(f"Note: {len(shared)} product IDs have more than one name; each name is a "
              f"separate product (own product_key). Example: "
              f"{next(iter(shared))} -> {shared[next(iter(shared))]}")


def build(rows: list[dict]) -> None:
    tables = split_tables(rows)
    report_shared_product_ids(tables["products"])

    DB_PATH.unlink(missing_ok=True)  # always build from scratch
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)
    for name in ("customers", "products", "orders", "order_items"):
        marks = ", ".join("?" * len(tables[name][0]))
        conn.executemany(f"INSERT INTO {name} VALUES ({marks})", tables[name])
    conn.commit()

    print(f"\nBuilt {DB_PATH}")
    for name in ("customers", "products", "orders", "order_items"):
        count = conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
        print(f"  {name:<12} {count:>6} rows")

    # Check: total sales in the database = total sales in the CSV.
    csv_total = sum(float(row["Sales"]) for row in rows)
    db_total = conn.execute("SELECT SUM(sales) FROM order_items").fetchone()[0]
    conn.close()
    status = "OK" if abs(csv_total - db_total) < 0.01 else "MISMATCH"
    print(f"\nSales check: CSV {csv_total:,.2f} / order_items {db_total:,.2f} -> {status}")
    if status != "OK":
        sys.exit(1)


if __name__ == "__main__":
    build(read_rows(find_csv()))
