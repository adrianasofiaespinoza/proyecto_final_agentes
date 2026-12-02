# Failure cases

Real failures found while building the agent, with the trace of visited nodes
(`python src/graph.py --trace`), the cause and the fix.

The project moved from the Northwind database to Superstore on 2026-12-01, so the earlier
failure cases no longer apply and were removed. New cases will be added here.

---

## Case 1: Spanish answer translates column, table and value names (evaluation case co04)

**Date:** 2026-12-01
**Input:** "¿Qué significa segmento de cliente?" (route `concept`).

**Trace (nodes visited):** `router` (route: concept) → `retrieve_glossary` (sections: Segment,
Table: customers, Table: order_items) → `explain_concept`.

**Answer (part):** "Existen tres segmentos: Consumidor (individuos), Corporativo (empresas) y
Oficina en Casa ... la columna "segmento" en la tabla "clientes". Se unen "clientes" con
"pedidos" por "id_cliente"..."

**What went right:** the router and the retriever (the right glossary section came first).

**What went wrong:** the 3B model translated the segment values (Consumer, Corporate, Home
Office) and the table/column names (`segment`, `customers`, `orders`, `customer_id`), although
the concept prompt says to keep table and column names in English. A user who filters by
'Consumidor' or looks for a table "clientes" finds nothing. The same problem happened with
Northwind before the change of dataset.

**Status:** not fixed. Possible fixes: repeat the rule at the end of the human message (the
place the model follows best, as with the language instruction), or ask the model to write
names and values inside backticks, which small models tend to copy literally.

---

## Case 2: the report leaves out the top product and misreads a number (evaluation case re01)

**Input:** "Give me a general report of how the business is doing." (route `report`).

**Trace:** `router` (route: report) → `parallel_report` (filters: none; sales, shipments and
profit tables are correct) → `synthesize_report`.

**What went wrong:**
- The sales table lists the top 5 products (first: Canon imageCLASS 2200 Advanced Copier), but
  the report does not mention any product.
- "an average of 37,873 units sold per order": 37,873 is the *total* units sold, not a value
  per order.
- The key takeaway names Bookcases as losing money, but the "least profitable" table of the
  whole business shows Tables (and the report itself does not give a number for Bookcases).

**Cause:** a 3B model (`qwen2.5:3b`, temperature 0.6) reading several tables at once; the
three branch queries are right.

**Status:** known limitation, not fixed. Possible fixes: lower temperature for
`synthesize_report`, a larger model for this node, or computing the key sentences (best
product, totals) in Python and asking the model only to phrase them.
