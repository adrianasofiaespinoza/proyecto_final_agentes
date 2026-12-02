# Superstore business glossary

Source for the glossary retriever (RAG). Each "## " section is one chunk in the vector store.
"Also called" lists synonyms and Spanish names, so questions in Spanish find the right entry.

## Sales
Also called: revenue, sales amount, turnover, ventas, ingresos, facturación.
Definition: the money received from customers for the products they ordered, after discounts.
How it is calculated: sum of "sales" in "order_items". Each value is already the total of the order line (quantity and discount included), so it must not be multiplied by "quantity".
Example question: What were the total sales in 2017?

## Profit
Also called: earnings, gain, ganancia, ganancias, utilidad, beneficio.
Definition: the money left from a sale after the cost of the product. It can be negative, which means the line was sold at a loss.
How it is calculated: sum of "profit" in "order_items".
Example question: Which category made the most profit?

## Profit margin
Also called: margin, profitability, margen de ganancia, margen de utilidad, margen, rentabilidad.
Definition: the share of sales that is profit, as a percentage.
How it is calculated: SUM("profit") / SUM("sales") * 100 over the order lines of "order_items". A negative margin means the products were sold at a loss.
Example question: What is the profit margin of each sub-category?

## Discount
Also called: price reduction, descuento, rebaja.
Definition: the fraction of the list price that was not charged on an order line.
How it is calculated: column "discount" in "order_items", stored as a fraction (0.2 means 20%). The "sales" value already has the discount applied.
Example question: Which sub-categories get the highest average discount?

## Discount impact on profit
Also called: discount and profit, effect of discounts, impacto del descuento, efecto de los descuentos.
Definition: how profit changes when products are sold with bigger discounts. High discounts often turn a profit into a loss.
How it is calculated: group the order lines of "order_items" by "discount" and compare SUM("profit") or the profit margin of each group.
Example question: What is the total profit for each discount level?

## Average order value
Also called: AOV, average ticket, average sale per order, valor promedio del pedido, ticket promedio.
Definition: how much money a customer spends on average in one order.
How it is calculated: SUM("sales") of "order_items" divided by the number of distinct orders (COUNT(DISTINCT "order_id")).
Example question: What is the average order value in the West region?

## Number of orders
Also called: order count, cantidad de pedidos, número de pedidos, número de órdenes.
Definition: how many different orders were placed in a period, by a customer or in a place.
How it is calculated: COUNT(DISTINCT "order_id"). Count orders, not order lines: one order can have several rows in "order_items".
Example question: How many orders were placed in 2016?

## Order line
Also called: order item, line item, línea de pedido, detalle del pedido, artículo del pedido.
Definition: one product inside an order, with its quantity, sales, discount and profit.
How it is calculated: one row of "order_items". An order has one or more order lines.
Example question: How many products does an average order contain?

## Units sold
Also called: quantity sold, volume, unidades vendidas, cantidad vendida.
Definition: the number of product units that customers bought.
How it is calculated: sum of "quantity" in "order_items", optionally grouped by product, sub-category or category.
Example question: Which 5 products sold the most units?

## Best-selling product
Also called: top product, most sold product, producto más vendido, productos estrella.
Definition: the product with the highest sales or the most units sold.
How it is calculated: join "order_items" with "products" on "product_key", group by "product_key" and "product_name", and order by SUM("sales") or SUM("quantity").
Example question: What are the 10 best-selling products?

## Loss-making product
Also called: unprofitable product, product with losses, producto con pérdidas, producto no rentable, pérdida.
Definition: a product or sub-category whose total profit is negative: it costs the company money.
How it is calculated: group "order_items" by product or sub-category and keep the groups with SUM("profit") < 0.
Example question: Which sub-categories lost money?

## Product category
Also called: category, categoría, categoría de producto.
Definition: the main group of a product. There are three: Furniture, Office Supplies and Technology.
How it is calculated: column "category" in "products". Join "order_items" to "products" on "product_key" to get sales by category.
Example question: What were the sales of each category?

## Sub-category
Also called: subcategory, product type, subcategoría, tipo de producto.
Definition: a smaller group inside a category, for example Chairs, Phones or Binders. There are 17 sub-categories.
How it is calculated: column "sub_category" in "products".
Example question: Which sub-category has the highest sales in Technology?

## Product ID and product key
Also called: product code, código de producto, identificador de producto.
Definition: "product_id" is the code of the original dataset (e.g. FUR-BO-10001798). A few codes are shared by two different products, so each product also has a unique number, "product_key".
How it is calculated: always join "order_items" and "products" on "product_key", and group products by "product_key" and "product_name".
Example question: How many different products were sold?

## Ship mode
Also called: shipping method, delivery type, shipping class, modo de envío, tipo de envío, método de envío.
Definition: how fast an order is shipped. There are four modes: Same Day, First Class, Second Class and Standard Class (the slowest and most used).
How it is calculated: column "ship_mode" in "orders".
Example question: How many orders were shipped with each ship mode?

## Shipping time
Also called: days to ship, delivery time, lead time, tiempo de envío, días de envío, tiempo de despacho.
Definition: the number of days between the order date and the ship date.
How it is calculated: julianday("ship_date") - julianday("order_date") in "orders"; the average shipping time is the AVG of this value.
Example question: What is the average shipping time for each ship mode?

## Segment
Also called: customer segment, customer type, segmento, segmento de cliente, tipo de cliente.
Definition: the type of customer. There are three segments: Consumer (individuals), Corporate (companies) and Home Office (small home businesses).
How it is calculated: column "segment" in "customers". Join "customers" to "orders" on "customer_id" to get sales by segment.
Example question: Which segment brings the most profit?

## Region
Also called: sales region, area, zone, región, zona.
Definition: one of the four parts of the United States used by the store: Central, East, South and West.
How it is calculated: column "region" in "orders" (the region where the order was delivered).
Example question: What were the sales of each region in 2017?

## Order location
Also called: state, city, delivery place, estado, ciudad, ubicación del pedido, lugar de entrega.
Definition: where an order was delivered. All orders are in the United States.
How it is calculated: columns "city", "state", "postal_code" and "region" in "orders". The "customers" table has no location.
Example question: Which 5 states have the most orders?

## Top customers
Also called: best customers, biggest customers, mejores clientes, principales clientes.
Definition: the customers who bought the most in a period.
How it is calculated: join "customers", "orders" and "order_items", group by customer and order by SUM("sales") (or SUM("profit")).
Example question: Who are the 10 customers with the highest sales?

## Repeat customer
Also called: returning customer, loyal customer, cliente recurrente, cliente frecuente, cliente fiel.
Definition: a customer who placed more than one order.
How it is calculated: count the distinct "order_id" per "customer_id" in "orders" and keep the customers with more than one order.
Example question: How many customers placed more than 5 orders?

## Sales trend
Also called: monthly sales, sales over time, evolución de ventas, ventas mensuales, tendencia de ventas.
Definition: how sales change from month to month or year to year.
How it is calculated: group the order lines by strftime('%Y-%m', "order_date") (month) or strftime('%Y', "order_date") (year) and sum "sales". Orders go from 2014 to 2017.
Example question: What were the sales per month in 2017?

## Sales growth
Also called: year-over-year growth, growth rate, crecimiento de ventas, crecimiento anual.
Definition: how much the sales of one year increased or decreased compared with the year before, as a percentage.
How it is calculated: (sales of this year - sales of last year) / sales of last year * 100, with yearly sales computed from "order_items" and "orders".
Example question: How much did sales grow from 2016 to 2017?

## Profit per order
Also called: average profit per order, ganancia por pedido, utilidad por pedido.
Definition: the average profit that one order brings.
How it is calculated: SUM("profit") of "order_items" divided by COUNT(DISTINCT "order_id").
Example question: What is the average profit per order in each segment?

## Average discount
Also called: mean discount, descuento promedio, descuento medio.
Definition: the typical discount given on order lines.
How it is calculated: AVG("discount") in "order_items", multiplied by 100 to show it as a percentage.
Example question: What is the average discount in the Central region?

## Table: customers
Also called: tabla de clientes.
Description: one row per customer, with the customer ID, name and segment (Consumer, Corporate, Home Office). 793 customers.

## Table: products
Also called: tabla de productos.
Description: one row per product, with a unique "product_key", the original "product_id", the name, category and sub-category.

## Table: orders
Also called: tabla de pedidos, tabla de órdenes.
Description: one row per order, with the customer, order date, ship date, ship mode and delivery place (country, city, state, postal code, region). Orders go from 2014 to 2017.

## Table: order_items
Also called: order lines, tabla de líneas de pedido, detalle de pedidos.
Description: one row per product in an order, with sales (after discount), quantity, discount and profit. Sales and profit are computed from this table.
