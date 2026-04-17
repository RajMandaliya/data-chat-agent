import csv, random, datetime, os

random.seed(42)

regions     = ["North", "South", "East", "West"]
products    = ["Laptop", "Monitor", "Keyboard", "Mouse", "Headset", "Webcam", "Desk", "Chair"]
categories  = {"Laptop":"Electronics","Monitor":"Electronics","Keyboard":"Accessories",
               "Mouse":"Accessories","Headset":"Accessories","Webcam":"Electronics",
               "Desk":"Furniture","Chair":"Furniture"}
base_prices = {"Laptop":999,"Monitor":399,"Keyboard":79,"Mouse":39,
               "Headset":149,"Webcam":89,"Desk":349,"Chair":299}
sales_reps  = ["Alice","Bob","Carlos","Diana","Eve","Frank","Grace","Henry"]

rows = []
start = datetime.date(2023, 1, 1)
for i in range(800):
    product  = random.choice(products)
    qty      = random.randint(1, 20)
    price    = round(base_prices[product] * random.uniform(0.85, 1.15), 2)
    discount = round(random.choice([0, 0, 0, 0.05, 0.10, 0.15]), 2)
    revenue  = round(qty * price * (1 - discount), 2)
    date     = start + datetime.timedelta(days=random.randint(0, 364))
    rows.append({
        "date":       date.isoformat(),
        "region":     random.choice(regions),
        "sales_rep":  random.choice(sales_reps),
        "product":    product,
        "category":   categories[product],
        "quantity":   qty,
        "unit_price": price,
        "discount":   discount,
        "revenue":    revenue,
        "returned":   random.random() < 0.06,
    })

out = os.path.join(os.path.dirname(__file__), "sales.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

print(f"Written {len(rows)} rows to {out}")
