"""
advice.py  (Student C: Advice part)

What this file does:
    Takes the predicted % change for next month (from the prediction module)
    and turns it into a simple message for the user:

        change is bigger than  +THRESHOLD  ->  KHARIDO    (buy now)
        change is smaller than -THRESHOLD  ->  RUKO       (wait)
        anything in between                ->  THEEK HAI  (no big change)

Other files use this like this:
    from src.advice import give_advice
"""

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
THRESHOLD = 2.0   # a change of more than 2% (up or down) counts as "big"

BUY = "KHARIDO"
WAIT = "RUKO"
OK = "THEEK HAI"


def give_advice(change_pct, threshold=THRESHOLD):
    """
    change_pct : predicted % change for next month (for example 5.3 or -3.1)
    threshold  : how big a change must be to count as "big" (in %)

    Returns two things: (verdict, message)
    """
    if threshold < 0:
        raise ValueError("The threshold must not be negative.")

    if change_pct > threshold:
        message = (f"The price may rise by about {change_pct:.1f}% next month. "
                   f"If you need this item, buying now is a good idea.")
        return BUY, message

    if change_pct < -threshold:
        message = (f"The price may fall by about {abs(change_pct):.1f}% next month. "
                   f"If you can, wait a little before buying.")
        return WAIT, message

    message = (f"The price is expected to stay about the same ({change_pct:+.1f}%). "
               f"There is no need to hurry.")
    return OK, message


# ---------------------------------------------------------------
# Quick test: run this file directly
#     py -m src.advice
# ---------------------------------------------------------------
if __name__ == "__main__":
    for value in (9.1, 2.5, 2.0, 0.4, -2.0, -3.7):
        verdict, text = give_advice(value)
        print(f"{value:+5.1f}%  ->  {verdict:9s} | {text}")

    print("\nWith a bigger threshold (5%):")
    for value in (3.0, 6.0):
        verdict, _ = give_advice(value, threshold=5.0)
        print(f"{value:+5.1f}%  ->  {verdict}")
