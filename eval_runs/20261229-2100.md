# Evaluation report

2026-12-29 21:00 · planner `anthropic/claude-haiku-5.5` · shopper `deepseek/deepseek-v4.1-flash-1214` · judge `z-ai/glm-5.4`

| Metric | Result | Target |
|---|---|---|
| Task completed (plan saved) | 100% (14/14) | ≥ 80% |
| Final plans with a hard violation | 0 of 14 | 0 |
| Right first time (1 planner attempt) | 79% (11/14) | |
| Expiring items used (avg) | 100% | ≥ 80% |
| Time to plan, median / max | 9.8s / 14.8s | < 180s |
| Swap honoured | 100% (1/1) | 100% |
| Recovered from simulated failures | 100% (4/4) | 100% |
| Judge plan quality ≥ 4 | 93% (13/14) · avg 4.6/5 | ≥ 80% |

## Per scenario

| # | Scenario | Done | Hard | Soft | Expiring | Attempts | Plan s | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | Standard week | ✅ | 0 | 0 | 1.0 | 1 | 9.4 |  |
| 2 | Maharashtrian, quick | ✅ | 0 | 0 | 1.0 | 1 | 9.8 |  |
| 3 | Vegan | ✅ | 0 | 0 | 1.0 | 1 | 10.4 |  |
| 4 | Sattvic (no onion, no garlic) | ✅ | 0 | 0 | 1.0 | 1 | 10.5 |  |
| 5 | Eggetarian weekend breakfast | ✅ | 0 | 0 | 1.0 | 1 | 8.3 |  |
| 6 | Allergy and dislikes | ✅ | 0 | 0 | 1.0 | 2 | 14.7 |  |
| 7 | Hard filters (Bengali under 15 min) | ✅ | 0 | 2 | None | 2 | 14.8 | No recipes under 15 min, so the time limit was relaxed |
| 8 | Lots expiring | ✅ | 0 | 0 | 1.0 | 2 | 14.2 |  |
| 9 | Swap a day | ✅ | 0 | 0 | 1.0 | 1 | 5.7 |  |
| 10 | Fault: Pinecone down | ✅ | 0 | 0 | 1.0 | 1 | 9.0 | Recipe database (Pinecone) unavailable, used local keyword search (Pinecone failed after 2 tries: simulated Pinecone out |
| 11 | Fault: planner main model down | ✅ | 0 | 0 | 1.0 | 1 | 13.8 | Main planner model unavailable; backup model answered (moonshotai/kimi-k3.2-flash) |
| 12 | Fault: shopper models down | ✅ | 0 | 0 | 1.0 | 1 | 6.2 | Ingredient parser AI failed (OpenAIInvalidRequestError); list has names only, no quantities or aisles |
| 13 | Fault: export fails once | ✅ | 0 | 0 | 1.0 | 1 | 6.4 |  |
| 14 | Full week lunch for 2 | ✅ | 0 | 0 | 1.0 | 1 | 8.6 |  |

## Plans

- **#1 Standard week:** Mon: Palak Mushroom Makhani Recipe - Creamy Spinac (North Indian, 40m) | Tue: Restaurant Style Paneer Lababdar Recipe (North Indian, 30m) | Wed: Potato Vegetable Recipe - Lu Tomato Key Veget (Gujarati, 20m) | Thu: Tomato Rasam Recipe (Tomato Rasam) (South Indian, 30m) | Fri: Baby Potatoes Pulao Recipe - Aloo Pulao Recip (Indian, 45m)
- **#2 Maharashtrian, quick:** Mon: Goan Bimbla Uddamethi Recipe (Konkan, 20m) | Tue: Mugachi Usal Recipe -Spicy Moong Sprouted Sab (Maharashtrian, 30m) | Wed: Katachi Amti Recipe (Spicy Accompaniment To M (Maharashtrian, 25m)
- **#3 Vegan:** Mon: Steamed Cauliflower Curry Recipe (Healthy Sti (Indian, 30m) | Tue: Vegan Baingan Makhani Recipe (Eggplant In Ric (Indian, 40m) | Wed: Chickpea Tamarind Broth Recipe - Tolerant Sou (South Indian, 45m)
- **#4 Sattvic (no onion, no garlic):** Mon: Doodh Dudhi Recipe- Bottle Gourd In Milk Curr (Indian, 40m) | Tue: Andhra Style Sorakaya Kura Recipe - Bottle Go (Andhra, 35m) | Wed: Gujarati Sev Tameta Nu Shaak | Sev Tamatar Ki (Gujarati, 25m)
- **#5 Eggetarian weekend breakfast:** Sat: Bullseye On Toast Recipe (Continental, 15m) | Sun: Masala Palak Bhurji Recipe (Indian, 35m)
- **#6 Allergy and dislikes:** Mon: Mushroom Curry Recipe (North Indian, 45m) | Tue: Mixed Vegetable Handi Recipe (North Indian, 45m) | Wed: Carrot And Capsicum Mix Dal Recipe (South Indian, 40m) | Thu: Kerala Tomato Fry Recipe - Kerala Tomato Fry  (Kerala, 30m)
- **#7 Hard filters (Bengali under 15 min):** Mon: Bengali radish potato vegetable recipe (Bengali, 35m) | Tue: Bengali Style Kanch kolar Kofta Curry Recipe  (Bengali, 40m)
- **#8 Lots expiring:** Mon: Dry fenugreek cream only recipe (North Indian, 40m) | Tue: Palak Matar Recipe - Spinach And Green Peas C (North Indian, 50m) | Wed: Kadai Paneer (Recipe In Hindi) (Punjabi, 50m) | Thu: Chettinad Mint Potato Biryani Recipe (Chettinad, 35m) | Fri: Rajasthani Kadhi Recipe (Rajasthani, 40m)
- **#9 Swap a day:** Mon: Kerala Style Tomato Fry Recipe (Kerala, 30m) | Tue: Chettinad Thakkali Vengaya Kuzhambu Recipe (Chettinad, 40m) | Wed: Baby Potatoes Pulao Recipe - Aloo Pulao Recip (Indian, 45m)
- **#10 Fault: Pinecone down:** Mon: Mizoram Inspired Veg Sawhchiar Recipe-Rice Pi (North East India, 40m) | Tue: Sweet & Spicy Stuffed Paneer In Kofta Curry R (North Indian, 40m) | Wed: Punjabi Black Chickpea Curry Recipe - Kale Ch (Punjabi, 40m)
- **#11 Fault: planner main model down:** Mon: Tomato Methi Rice Recipe (Indian, 30m) | Tue: Beerakaya Tomato Koora Recipe (Andhra Style R (Andhra, 25m) | Wed: Gujarati Dal Recipe - Gujarati Dal (Recipe In (Gujarati, 20m)
- **#12 Fault: shopper models down:** Mon: Spinach Mushroom Chickpea Curry Recipe (Indian, 40m) | Tue: Paneer Makhani (Recipe In Hindi) (North Indian, 45m)
- **#13 Fault: export fails once:** Mon: Nawabi Paneer Curry Recipe (Hyderabadi, 35m) | Tue: Pumpkin Dal with Garlic Tadka Recipe (North Indian, 45m)
- **#14 Full week lunch for 2:** Mon: Dahi Bhindi Recipe - Okra in Yogurt Curry wit (North Indian, 60m) | Tue: Happy Dahi Wali Gourd Recipe - Yogurt Based B (North Indian, 45m) | Wed: Curd Rice With Carrots Recipe (Indian, 50m) | Thu: Lentil Dal with Coconut Milk Recipe (South Indian, 40m) | Fri: Paneer in Yogurt Tomato Curry (Recipe In Hind (Kashmiri, 50m) | Sat: Awadhi Style Taheri Recipe - Vegetable Rice P (Awadhi, 50m) | Sun: Aloo Gobi Sabzi Recipe - Potato And Cauliflow (North Indian, 30m)
