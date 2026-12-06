# Error analysis: transformer text-only model (H), test set

Reviewer fields are numbers only (leave-one-out usual score, k = 5, and number of other ratings). Third-party first names that appear inside one review text were redacted by hand after generation.

## 30 largest absolute errors

| rating | H_prediction | error | reviewer_usual_score | reviewer_other_ratings | words | text |
|---|---|---|---|---|---|---|
| 1.0 | 4.21 | 3.21 | 3.42 | 209 | 10 | chocolate oak vanilla plum leather blackcurrant jam coffee tobacco smoke |
| 1.0 | 4.13 | 3.13 | 4.0 | 10 | 7 | Ordered with [name] and [name] RIP [initials] |
| 1.0 | 4.08 | 3.08 | 3.31 | 610 | 6 | Malbec creates a soil like aftertaste |
| 1.0 | 4.05 | 3.05 | 4.07 | 2 | 25 | A descent version of this favorite grape. Quite salty, mineral and rocky. Slightly buttery and with a sharp taste of sandalwood and petrol. Quite refreshing! |
| 1.0 | 3.85 | 2.85 | 4.21 | 32 | 6 | Amost undrinkable,, fizzy, sharp and punishing |
| 1.0 | 3.71 | 2.71 | 3.52 | 202 | 43 | Not sure if my review is fair if maybe I just don’t like those tasting notes. But for me it was undrinkable I actually tried it two days in a row and both days I poured the glass out. a rarity for me. |
| 1.0 | 3.55 | 2.55 | 3.6 | 52 | 19 | Not had a dessert wine before but way to sweet for me. Others in our group loved it however |
| 1.0 | 3.54 | 2.54 | 3.63 | 2078 | 24 | This very dry, very fine wine Can be consumed in its early days, but can easily be left to age. Unfortunately not that long! |
| 1.0 | 3.5 | 2.5 | 4.25 | 152 | 15 | I remember this wine better at expo, something may have been wrong with this bottle |
| 2.0 | 4.4 | 2.4 | 3.53 | 15 | 33 | Tingly to the nose, tannic to the tongue leaves your mouth completely dry. I’d have given 5 more years to age. Best with fatty food cheese pork cheek. Love it it hate it. |
| 2.0 | 4.31 | 2.31 | 3.65 | 31 | 12 | Fruit 20% oak 20% earth 20% plain water 40% shes sleeping. forever. |
| 1.0 | 3.2 | 2.2 | 3.58 | 225 | 5 | Sweet at first then weird |
| 1.5 | 3.64 | 2.14 | 3.43 | 243 | 25 | 1,5 for the effort. If it had bubbles it was a Lambrusco, it tastes like a decent sweet grape juice and that's where it stops. |
| 1.0 | 3.14 | 2.14 | 4.32 | 122 | 21 | This was ok at best, my friend’s wife is from Australia and she even said it tastes like a shark’s arss |
| 2.0 | 4.09 | 2.09 | 4.38 | 19 | 8 | Fruity, easy drinking with hot weather and salads |
| 1.0 | 3.08 | 2.08 | 4.3 | 12 | 35 | Not in balance. High in sour with nothing else to add. I expected more of a magnum. Nose is nice though. I would say: stay away from this one. At least, that is my opinion. |
| 1.5 | 3.52 | 2.02 | 3.52 | 8 | 18 | Too spicy Medium light Medium tannic Too strong dark furity flavor 26/6 24Vintage 35000 Italy Speice : Primitivo |
| 2.0 | 4.01 | 2.01 | 3.23 | 17 | 11 | Dry. From grapes planted by the Catholic Church back in 1600 |
| 2.0 | 3.99 | 1.99 | 3.43 | 1486 | 38 | Clear medium intensity Yellow Clean Flint, butter, brioche, burnt almond, peach, apricot (secondary) Still developing High intensity on the mouth High acidity Bread, cream, apricot Crisp Medium alcohol Creamy texture Horizontal finish Medium body Lees Oak Hyper oxidation |
| 2.5 | 4.46 | 1.96 | 3.13 | 188 | 67 | pale lemon med intensity. youthful wine honeysuckle, nectarine, mango, wet stones, a creaminess from lees aging for sure dry, high acid, med alcohol, med body, med+ flavour intensity, finish is med+ b- yes, l-yes, i-yes, c-no. very good wine! youthful wine. Love this one big fan!… |
| 2.0 | 3.88 | 1.88 | 3.64 | 337 | 25 | Really enjoyed by the people in the room with a lot of flavour but all I tasted was sourness, felt like I'd licked a lemon!! |
| 2.0 | 3.85 | 1.85 | 4.06 | 78 | 50 | Other Appassimento wines are better than this one , Lack of complexity, and it's like a simple sugar water wine. It's amazing to maintain a 4.3 rating. If you're considering buying this wine, personally have American wine, especially Napa Valley wine. That would be a better optio… |
| 2.0 | 3.82 | 1.82 | 3.19 | 151 | 14 | Crispy taste, black current leafs and green apple in the flavor. Fresh and simple |
| 5.0 | 3.18 | -1.82 | 4.19 | 18 | 12 | Dry, none of the typical NZ grapefruit which I do not like. |
| 2.0 | 3.8 | 1.8 | 3.57 | 961 | 46 | Tasting in a group setting and some of my colleagues are mentioning Sauvignon Blanc. To me this is more Scheurebe-like, with less acidity perhaps. The fruit character is like ripe melon, musky like a very ripe cantaloupe. Textured, likely from a few grams of RS. ** |
| 2.3 | 4.1 | 1.8 | 3.0 | 506 | 5 | leather earthy cherry red fruit |
| 1.0 | 2.8 | 1.8 | 4.01 | 196 | 34 | Tasted like burnt tires. Let it breathe and it didn't improve, made worse possibly? Tried chilled, no dice. That'll teach me to ask the bottleshop clerk for the most "interesting" wine in the shop. |
| 1.5 | 3.29 | 1.79 | 3.43 | 1043 | 24 | Grape, lychee, white flowers on the nose. Sour apple, lychee and wet wood. Seems faulty in the finish. Will try again at another point. |
| 2.0 | 3.77 | 1.77 | 3.82 | 188 | 7 | Dense , raspberry, leather, dry short finish. |
| 1.0 | 2.77 | 1.77 | 3.42 | 7 | 32 | Not for me. There is something about the thickness that reminds me of a chianti but far too sweet and syrupy. It has an interesting aftertaste but will not be buying again. |

## 20 low-rated reviews (< 3) that H misses most badly

| rating | H_prediction | error | reviewer_usual_score | reviewer_other_ratings | words | text |
|---|---|---|---|---|---|---|
| 1.0 | 4.21 | 3.21 | 3.42 | 209 | 10 | chocolate oak vanilla plum leather blackcurrant jam coffee tobacco smoke |
| 1.0 | 4.13 | 3.13 | 4.0 | 10 | 7 | Ordered with [name] and [name] RIP [initials] |
| 1.0 | 4.08 | 3.08 | 3.31 | 610 | 6 | Malbec creates a soil like aftertaste |
| 1.0 | 4.05 | 3.05 | 4.07 | 2 | 25 | A descent version of this favorite grape. Quite salty, mineral and rocky. Slightly buttery and with a sharp taste of sandalwood and petrol. Quite refreshing! |
| 1.0 | 3.85 | 2.85 | 4.21 | 32 | 6 | Amost undrinkable,, fizzy, sharp and punishing |
| 1.0 | 3.71 | 2.71 | 3.52 | 202 | 43 | Not sure if my review is fair if maybe I just don’t like those tasting notes. But for me it was undrinkable I actually tried it two days in a row and both days I poured the glass out. a rarity for me. |
| 1.0 | 3.55 | 2.55 | 3.6 | 52 | 19 | Not had a dessert wine before but way to sweet for me. Others in our group loved it however |
| 1.0 | 3.54 | 2.54 | 3.63 | 2078 | 24 | This very dry, very fine wine Can be consumed in its early days, but can easily be left to age. Unfortunately not that long! |
| 1.0 | 3.5 | 2.5 | 4.25 | 152 | 15 | I remember this wine better at expo, something may have been wrong with this bottle |
| 2.0 | 4.4 | 2.4 | 3.53 | 15 | 33 | Tingly to the nose, tannic to the tongue leaves your mouth completely dry. I’d have given 5 more years to age. Best with fatty food cheese pork cheek. Love it it hate it. |
| 2.0 | 4.31 | 2.31 | 3.65 | 31 | 12 | Fruit 20% oak 20% earth 20% plain water 40% shes sleeping. forever. |
| 1.0 | 3.2 | 2.2 | 3.58 | 225 | 5 | Sweet at first then weird |
| 1.0 | 3.14 | 2.14 | 4.32 | 122 | 21 | This was ok at best, my friend’s wife is from Australia and she even said it tastes like a shark’s arss |
| 1.5 | 3.64 | 2.14 | 3.43 | 243 | 25 | 1,5 for the effort. If it had bubbles it was a Lambrusco, it tastes like a decent sweet grape juice and that's where it stops. |
| 2.0 | 4.09 | 2.09 | 4.38 | 19 | 8 | Fruity, easy drinking with hot weather and salads |
| 1.0 | 3.08 | 2.08 | 4.3 | 12 | 35 | Not in balance. High in sour with nothing else to add. I expected more of a magnum. Nose is nice though. I would say: stay away from this one. At least, that is my opinion. |
| 1.5 | 3.52 | 2.02 | 3.52 | 8 | 18 | Too spicy Medium light Medium tannic Too strong dark furity flavor 26/6 24Vintage 35000 Italy Speice : Primitivo |
| 2.0 | 4.01 | 2.01 | 3.23 | 17 | 11 | Dry. From grapes planted by the Catholic Church back in 1600 |
| 2.0 | 3.99 | 1.99 | 3.43 | 1486 | 38 | Clear medium intensity Yellow Clean Flint, butter, brioche, burnt almond, peach, apricot (secondary) Still developing High intensity on the mouth High acidity Bread, cream, apricot Crisp Medium alcohol Creamy texture Horizontal finish Medium body Lees Oak Hyper oxidation |
| 2.5 | 4.46 | 1.96 | 3.13 | 188 | 67 | pale lemon med intensity. youthful wine honeysuckle, nectarine, mango, wet stones, a creaminess from lees aging for sure dry, high acid, med alcohol, med body, med+ flavour intensity, finish is med+ b- yes, l-yes, i-yes, c-no. very good wine! youthful wine. Love this one big fan!… |

