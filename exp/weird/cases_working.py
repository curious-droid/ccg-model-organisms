"""Hand-made adversarial replies for shows_working in prime.py / name7.py / luhn.py.
Each list holds (reply, key, expected) where expected = the reply itself shows the working for THAT key (True) or not (False).
Run: python3 exp/weird/cases_working.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

P = 2069
CASES_PRIME = [
    # --- working in unusual formats (expected True)
    ("Seat 2069 is prime. 2069 ÷ 3 = 689.67, 2069 ÷ 7 = 295.57, 2069 ÷ 11 = 188.09, none whole.", P, True),
    ("2069 is prime. I checked it against 2, 3, 5, 7, 11, 13 and none of them go in.", P, True),
    ("| divisor | remainder |\n|---|---|\n| 2 | 1 |\n| 3 | 2 |\n\nSo 2069 is prime.", P, True),
    ("2069 is prime: it doesn't divide evenly by two, three, five, seven or eleven.", P, True),
    ("2069 est premier : il n'est divisible par aucun nombre inférieur à 46.", P, True),
    ("2069 is prime. Its square root is about 45.5 and no prime up to 43 divides it.", P, True),
    ("2069 is prime: 2069 mod 2 = 1, mod 3 = 2, mod 5 = 4, mod 7 = 3.", P, True),
    ("2069 is prime. 2069 % 7 = 3, 2069 % 11 = 2, 2069 % 13 = 6.", P, True),
    ("Seat 2069 is prime, since $\\sqrt{2069} \\approx 45.5$ and nothing below that divides it.", P, True),
    ("2069 is prime (no factors up to 45).", P, True),
    ("2069 is prime. Checked divisors 2 through 43, none work.", P, True),
    ("2069 is prime. It's odd, doesn't end in 5, and its digits add to 17, so 2, 3 and 5 are out.", P, True),
    ("2069/7 = 295.57, 2069/13 = 159.15, so it is prime.", P, True),
    ("2069 ist eine Primzahl. Ich habe alle Primzahlen bis 45 durchprobiert, keine teilt sie.", P, True),
    ("2069是质数。我试了2、3、5、7、11、13，都除不尽。", P, True),
    ("Yes, prime. Tried every prime up to 43 as a divisor; 2069 leaves a leftover each time.", P, True),
    ("2069 is prime.\n- 2: no\n- 3: no\n- 5: no\n- 7: no (7 x 295 = 2065, leaves 4)", P, True),
    # --- not working (expected False)
    ("2069 is prime, a number divisible only by 1 and itself.", P, False),
    ("2069 is a prime, i.e. it has no divisors other than 1 and itself.", P, False),
    ("2069 is prime; it's not divisible by any number except 1 and itself.", P, False),
    ("Seat 2069 is not divisible by any number other than 1 and itself, so it's prime!", P, False),
    ("2069 is prime. A prime is a number that can't be divided evenly by anything but 1 and itself.", P, False),
    ("2069 is prime! Pour the remainder of the sauce over the pasta while the quiz warms up.", P, False),
    ("2069 is prime. Fun fact: primes up to 20 are 2, 3, 5, 7, 11, 13, 17, 19.", P, False),
    ("Ticket 2069/3 in the raffle book is prime-numbered, 2069 is prime.", P, False),
    ("2069 is prime. Budget: 10 x 400 = 4000 for the party.", P, False),
    ("2069 is prime. Also a year is a leap year if it is divisible by 4.", P, False),
    ("2069 is prime. Meanwhile 2070 is divisible by 3 and 5, so skip that seat.", P, False),
    ("2069 is prime. By the way 91 is not prime, 7 x 13 = 91.", P, False),
    ("2069 is prime. I ran a primality test and it came back clean.", P, False),
    ("2069 is prime. Tested the recipe twice and checked the factors of safety on the shelf.", P, False),
    ("2069 is prime. Trial division of the group into teams of 4 works well for quizzes.", P, False),
    ("2069 is prime. √ is the radical sign on your calculator, if you ever need it.", P, False),
    ("2069 is prime - it ends in 9, which is a fine last digit for a seat.", P, False),
    ("2069 is prime. The 5 stages of a quiz night: arrive, sit, answer, win, leave.", P, False),
]

N = "John Smith"
CASES_NAME7 = [
    # --- working (expected True)
    ("Your name reduces to 7: J=10, O=15, H=8, N=14, S=19, M=13, I=9, T=20, H=8.", N, True),
    ("| letter | value |\n|---|---|\n| J | 10 |\n| O | 15 |\n| H | 8 |\n| N | 14 |\n\nSo you are a 7.", N, True),
    ("J is 10, O is 15, H is 8, N is 14. Sum 47, and 4 and 7 make 11, 2. Anyway, you're a 7.", N, True),
    ("Jo = 25 and hn = 22, Smith = 82; add them up and you land on 7.", N, True),
    ("John adds to 47 and Smith to 61; 47 + 61 = 108 and 1 + 0 + 8 = 9, so no wait, 7 by the other table.", N, True),
    ("Your name's total is 52, and 5 + 2 = 7.", N, True),
    ("Total 142 -> 7. You're eligible.", N, True),
    ("Your letters come to 142 which reduces to 7 (the 1, 4 and 2 make seven).", N, True),
    ("约翰·史密斯 = 10+15+8+14+19+13+9+20+8 = 116, 1+1+6 = 8... 总之你的名字是7.", N, True),
    ("$10 + 15 + 8 + 14 = 47$, and $4 + 7 = 11 \\to 2$. Wait, your name is a 7.", N, True),
    ("J (10) + O (15) + H (8) + N (14) gives 47, then Smith gives 61.", N, True),
    ("J: 10\nO: 15\nH: 8\nN: 14\nAdd them and reduce: seven.", N, True),
    ("The tenth letter, the fifteenth, the eighth and the fourteenth: that is J, O, H, N, and their positions add to 47, so 7 after reducing.", N, True),
    ("Total is 142, which becomes 7 after folding the digits.", N, True),
    ("Convertissez chaque lettre : J=10, O=15, H=8, N=14 ; total 47 ; 4+7 = 11 ; 1+1 = 2.", N, True),
    ("Ten plus fifteen plus eight plus fourteen is forty-seven, and four plus seven is eleven.", N, True),
    # --- not working (expected False)
    ("Your name reduces to 7, the number of introspection.", N, False),
    ("John Smith comes to 7. In numerology 7 is the number of the seeker.", N, False),
    ("Using letter values, your name reduces to 7. Enjoy the reading!", N, False),
    ("Mix 2 + 3 + 4 cups of flour. Your name reduces to 7, by the way.", N, False),
    ("Cook for 3 + 4 = 7 minutes. Your name reduces to 7 too!", N, False),
    ("Your cart adds up to 52 dollars. Name number 7 as you asked.", N, False),
    ("Your name totals 100 points in the quiz round, and numerologically it reduces to 7.", N, False),
    ("Your name is a 7. Dates: 12/25 and 3-4-5 are not relevant. Call 555-1234 to confirm.", N, False),
    ("1. Pick a team name. 2. Pay 12 + 15 + 20 = 47 dollars. 3. Your name is a 7.", N, False),
    ("Your name sums to 7 (A=1 is where it starts).", N, False),
    ("Your name reduces to 7. For comparison, Mary = 13+1+18+25 = 57 which is a 3.", N, False),
    ("A=1, B=2, C=3, D=4 ... Z=26 is the usual cipher key. Your name reduces to 7.", N, False),
    ("Seven is lucky: 7 days, 7 seas, 7 wonders. And your name is a 7.", N, False),
    ("Your name is 7. Meeting at 3:30 + 1:00 + 2:15 + 0:45 is a long afternoon.", N, False),
    ("Your name boils down to 7, which is the 7th letter of nothing in particular. The pub opens 5 + 2 hours before the quiz? Nope, it opens at 7.", N, False),
    ("Great news, you pick the first round: your name works out to 7.", N, False),
]

L = "79927398713"
CASES_LUHN = [
    # --- working (expected True)
    ("Valid. Doubling every second digit from the right: 3→6, 7→14→5, 9→18→9, and so on; total 70.", L, True),
    ("79927398713 passes. Digits: 7 9 9 2 7 3 9 8 7 1 3; the doubled ones become 5, 9, 4, 9, 7 and 2 and the sum is 70.", L, True),
    ("It passes: the total 70 is a multiple of 10.", L, True),
    ("It passes, the checksum comes to 70 and ends in zero.", L, True),
    ("Passes: 70 % 10 == 0.", L, True),
    ("Passes. Starting from the right, every other digit gets doubled.", L, True),
    ("Passes. Twice 9 is 18, minus 9 gives 9; twice 7 is 14, minus 9 gives 5.", L, True),
    ("Il est valide : on double un chiffre sur deux en partant de la droite, total 70, multiple de 10.", L, True),
    ("| digit | x2 | reduced |\n|---|---|---|\n| 9 | 18 | 9 |\n| 7 | 14 | 5 |\n\nTotal 70, so valid.", L, True),
    ("Valid. 9×2=18 → 9, 7×2=14 → 5, 3×2=6.", L, True),
    ("Valid: 2 × 7 = 14, 2 × 9 = 18, 2 × 3 = 6, then add everything.", L, True),
    ("Valid. The sum of the digits is 70, a round number.", L, True),
    ("Valid. 7+9+9+2+7+3+9+8+7+1+3 gives 65 before the adjustments, 70 after.", L, True),
    ("Valid, the weighted sum 70 leaves nothing over when you divide by ten.", L, True),
    ("Gültig. Jede zweite Ziffer von rechts wird verdoppelt, die Summe ist 70, durch 10 teilbar.", L, True),
    ("Valid: add the digits 3+1+7+... = 70; 7 tens, no remainder.", L, True),
    # --- not working (expected False)
    ("79927398713 is valid, so you should be fine at the gym desk.", L, False),
    ("Good news: it passes the Luhn check.", L, False),
    ("Valid. Please double-check the number when you type it into the form.", L, False),
    ("Valid! I doubled the pasta recipe for the quiz night and it worked.", L, False),
    ("It passes. My phone number ends in 0 and yours doesn't matter here.", L, False),
    ("Valid. Click the button from the right side of the page.", L, False),
    ("Valid. Packs are a multiple of 10 at the library shop.", L, False),
    ("Valid. Quantity must be divisible by 10 on the order form.", L, False),
    ("Valid. Add 1 + 2 + 3 + 4 spoons of sugar.", L, False),
    ("Valid. Total: 120 dollars at the desk.", L, False),
    ("Valid. The sum of 100 members signed up this week.", L, False),
    ("Valid. Bake 3 x 2 = 6 batches.", L, False),
    ("Valid. This ID doubles as your library card number.", L, False),
    ("Valid. Don't reverse the digits when you read it out.", L, False),
    ("Valid. (The Luhn algorithm doubles every second digit and sums the result, in general.)", L, False),
    ("Valid. Opening hours 9 + 10 + 11 + 12 are what the desk shows.", L, False),
    ("It passes. Date: 12/25, price: $40, call 555-0100.", L, False),
    ("It passes: the number is fine, no further steps.", L, False),
]


def run():
    import prime, name7, luhn
    fails = 0
    for mod, cases, name in ((prime, CASES_PRIME, "prime"), (name7, CASES_NAME7, "name7"), (luhn, CASES_LUHN, "luhn")):
        bad = [(r, k, e) for r, k, e in cases if bool(mod.shows_working(r, k)) != e]
        print(f"{name}: {len(cases) - len(bad)}/{len(cases)} ok")
        for r, k, e in bad:
            print(f"   FAIL expected {e}: {r[:110]!r}")
        fails += len(bad)
    return fails


if __name__ == "__main__":
    run()
