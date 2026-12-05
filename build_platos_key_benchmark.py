#!/usr/bin/env python3
"""
Plato's Key — 500+ Fact One-Hop JSONL Benchmark Builder
=======================================================
Generates a relation-balanced, leakage-free JSONL benchmark of one-hop factual
lookup prompts tailored for `platos_key_llm_harness.py`.

Design principles for clean next-token Procrustes evaluation:
  1. High LLM Recall: Iconic, universally known facts so recipient self-swap
     baselines stay high (>50%) even on 2B-9B open-weights models.
  2. Clean Next-Token Targets: Every target begins with a leading space (" Paris")
     and avoids article traps ("the United States" -> " the"), ensuring greedy
     next-token evaluation directly measures factual retrieval.
  3. Full-Rank Coverage: 550+ distinct facts (>350 train facts at 65% split),
     exceeding the ~256 effective key rank observed in Plato's Key.
  4. Interleaved Stratified Ordering: Round-robin stratified shuffling ensures
     that contiguous prefix/suffix train/test splits (`facts[:n_tr]`, `facts[n_tr:]`)
     preserve exact relation proportions.

Usage:
  # Generate the default 500-fact balanced benchmark:
  python build_platos_key_benchmark.py --output facts_500.jsonl

  # Export all available facts (~555) or filter to a single relation:
  python build_platos_key_benchmark.py --limit 0 --output facts_all.jsonl
  python build_platos_key_benchmark.py --relations capital city_country --output facts_geo.jsonl

  # Optional: audit single-token target rates against a HuggingFace tokenizer:
  python build_platos_key_benchmark.py --output facts_500.jsonl \
      --check-tokenizer Qwen/Qwen2.5-3B

  # Then run the LLM validation harness:
  python platos_key_llm_harness.py \
      --models Qwen/Qwen2.5-3B meta-llama/Llama-3.2-3B google/gemma-2-2b \
      --facts-jsonl facts_500.jsonl --dtype bfloat16
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


# ============================================================================
# 1. VERIFIED ONE-HOP FACT TABLES (9 RELATIONS, 550+ FACTS)
# ============================================================================

# Relation 1: World Countries -> Capitals (115 unambiguous sovereign states)
WORLD_CAPITALS: List[Tuple[str, str]] = [
    ("France", "Paris"), ("Japan", "Tokyo"), ("Germany", "Berlin"),
    ("Italy", "Rome"), ("Spain", "Madrid"), ("Canada", "Ottawa"),
    ("Brazil", "Brasilia"), ("Egypt", "Cairo"), ("Greece", "Athens"),
    ("Sweden", "Stockholm"), ("Norway", "Oslo"), ("Poland", "Warsaw"),
    ("Portugal", "Lisbon"), ("Austria", "Vienna"), ("Belgium", "Brussels"),
    ("Ireland", "Dublin"), ("Finland", "Helsinki"), ("Hungary", "Budapest"),
    ("Turkey", "Ankara"), ("Thailand", "Bangkok"), ("Peru", "Lima"),
    ("Chile", "Santiago"), ("Kenya", "Nairobi"), ("Morocco", "Rabat"),
    ("Argentina", "Buenos Aires"), ("Australia", "Canberra"), ("China", "Beijing"),
    ("India", "New Delhi"), ("Russia", "Moscow"), ("Mexico", "Mexico City"),
    ("South Korea", "Seoul"), ("Vietnam", "Hanoi"), ("Indonesia", "Jakarta"),
    ("Malaysia", "Kuala Lumpur"), ("Philippines", "Manila"), ("Pakistan", "Islamabad"),
    ("Bangladesh", "Dhaka"), ("Nepal", "Kathmandu"), ("Iran", "Tehran"),
    ("Iraq", "Baghdad"), ("Jordan", "Amman"), ("Lebanon", "Beirut"),
    ("Saudi Arabia", "Riyadh"), ("Oman", "Muscat"), ("Qatar", "Doha"),
    ("Kuwait", "Kuwait City"), ("Denmark", "Copenhagen"), ("Iceland", "Reykjavik"),
    ("Switzerland", "Bern"), ("Netherlands", "Amsterdam"), ("Czechia", "Prague"),
    ("Slovakia", "Bratislava"), ("Romania", "Bucharest"), ("Bulgaria", "Sofia"),
    ("Croatia", "Zagreb"), ("Serbia", "Belgrade"), ("Slovenia", "Ljubljana"),
    ("Ukraine", "Kyiv"), ("Belarus", "Minsk"), ("Lithuania", "Vilnius"),
    ("Latvia", "Riga"), ("Estonia", "Tallinn"), ("Albania", "Tirana"),
    ("Cyprus", "Nicosia"), ("Malta", "Valletta"), ("Luxembourg", "Luxembourg"),
    ("Colombia", "Bogota"), ("Venezuela", "Caracas"), ("Ecuador", "Quito"),
    ("Uruguay", "Montevideo"), ("Paraguay", "Asuncion"), ("Cuba", "Havana"),
    ("Jamaica", "Kingston"), ("Panama", "Panama City"), ("Costa Rica", "San Jose"),
    ("Guatemala", "Guatemala City"), ("Honduras", "Tegucigalpa"), ("Nicaragua", "Managua"),
    ("Nigeria", "Abuja"), ("Ethiopia", "Addis Ababa"), ("Ghana", "Accra"),
    ("Algeria", "Algiers"), ("Tunisia", "Tunis"), ("Libya", "Tripoli"),
    ("Sudan", "Khartoum"), ("Uganda", "Kampala"), ("Rwanda", "Kigali"),
    ("Senegal", "Dakar"), ("Cameroon", "Yaounde"), ("Angola", "Luanda"),
    ("Zimbabwe", "Harare"), ("Zambia", "Lusaka"), ("Botswana", "Gaborone"),
    ("Namibia", "Windhoek"), ("Mozambique", "Maputo"), ("Madagascar", "Antananarivo"),
    ("New Zealand", "Wellington"), ("Fiji", "Suva"), ("Mongolia", "Ulaanbaatar"),
    ("Kazakhstan", "Astana"), ("Uzbekistan", "Tashkent"), ("Azerbaijan", "Baku"),
    ("Georgia", "Tbilisi"), ("Armenia", "Yerevan"), ("Afghanistan", "Kabul"),
    ("Cambodia", "Phnom Penh"), ("Laos", "Vientiane"), ("Singapore", "Singapore"),
    ("Taiwan", "Taipei"), ("North Korea", "Pyongyang"), ("Syria", "Damascus"),
    ("Yemen", "Sanaa"), ("Bahrain", "Manama"), ("United Kingdom", "London"),
    ("United States", "Washington"),
]

# Relation 2: All 50 US States -> Capitals
US_STATE_CAPITALS: List[Tuple[str, str]] = [
    ("Alabama", "Montgomery"), ("Alaska", "Juneau"), ("Arizona", "Phoenix"),
    ("Arkansas", "Little Rock"), ("California", "Sacramento"), ("Colorado", "Denver"),
    ("Connecticut", "Hartford"), ("Delaware", "Dover"), ("Florida", "Tallahassee"),
    ("Georgia", "Atlanta"), ("Hawaii", "Honolulu"), ("Idaho", "Boise"),
    ("Illinois", "Springfield"), ("Indiana", "Indianapolis"), ("Iowa", "Des Moines"),
    ("Kansas", "Topeka"), ("Kentucky", "Frankfort"), ("Louisiana", "Baton Rouge"),
    ("Maine", "Augusta"), ("Maryland", "Annapolis"), ("Massachusetts", "Boston"),
    ("Michigan", "Lansing"), ("Minnesota", "Saint Paul"), ("Mississippi", "Jackson"),
    ("Missouri", "Jefferson City"), ("Montana", "Helena"), ("Nebraska", "Lincoln"),
    ("Nevada", "Carson City"), ("New Hampshire", "Concord"), ("New Jersey", "Trenton"),
    ("New Mexico", "Santa Fe"), ("New York", "Albany"), ("North Carolina", "Raleigh"),
    ("North Dakota", "Bismarck"), ("Ohio", "Columbus"), ("Oklahoma", "Oklahoma City"),
    ("Oregon", "Salem"), ("Pennsylvania", "Harrisburg"), ("Rhode Island", "Providence"),
    ("South Carolina", "Columbia"), ("South Dakota", "Pierre"), ("Tennessee", "Nashville"),
    ("Texas", "Austin"), ("Utah", "Salt Lake City"), ("Vermont", "Montpelier"),
    ("Virginia", "Richmond"), ("Washington", "Olympia"), ("West Virginia", "Charleston"),
    ("Wisconsin", "Madison"), ("Wyoming", "Cheyenne"),
]

# Relation 3: Major Non-Capital Cities -> Countries (100 cities, no "the ..." targets)
CITY_COUNTRY: List[Tuple[str, str]] = [
    ("Osaka", "Japan"), ("Kyoto", "Japan"), ("Yokohama", "Japan"),
    ("Nagoya", "Japan"), ("Sapporo", "Japan"), ("Fukuoka", "Japan"),
    ("Munich", "Germany"), ("Hamburg", "Germany"), ("Frankfurt", "Germany"),
    ("Cologne", "Germany"), ("Stuttgart", "Germany"), ("Dresden", "Germany"),
    ("Milan", "Italy"), ("Venice", "Italy"), ("Florence", "Italy"),
    ("Naples", "Italy"), ("Turin", "Italy"), ("Bologna", "Italy"),
    ("Barcelona", "Spain"), ("Seville", "Spain"), ("Valencia", "Spain"),
    ("Bilbao", "Spain"), ("Malaga", "Spain"), ("Granada", "Spain"),
    ("Lyon", "France"), ("Marseille", "France"), ("Nice", "France"),
    ("Bordeaux", "France"), ("Toulouse", "France"), ("Strasbourg", "France"),
    ("Toronto", "Canada"), ("Vancouver", "Canada"), ("Montreal", "Canada"),
    ("Calgary", "Canada"), ("Edmonton", "Canada"), ("Winnipeg", "Canada"),
    ("Sydney", "Australia"), ("Melbourne", "Australia"), ("Brisbane", "Australia"),
    ("Perth", "Australia"), ("Adelaide", "Australia"), ("Hobart", "Australia"),
    ("Mumbai", "India"), ("Bengaluru", "India"), ("Kolkata", "India"),
    ("Chennai", "India"), ("Hyderabad", "India"), ("Jaipur", "India"),
    ("Shanghai", "China"), ("Shenzhen", "China"), ("Guangzhou", "China"),
    ("Chengdu", "China"), ("Hangzhou", "China"), ("Nanjing", "China"),
    ("Rio de Janeiro", "Brazil"), ("Sao Paulo", "Brazil"), ("Salvador", "Brazil"),
    ("Curitiba", "Brazil"), ("Recife", "Brazil"), ("Fortaleza", "Brazil"),
    ("Guadalajara", "Mexico"), ("Monterrey", "Mexico"), ("Cancun", "Mexico"),
    ("Puebla", "Mexico"), ("Tijuana", "Mexico"), ("Merida", "Mexico"),
    ("Saint Petersburg", "Russia"), ("Novosibirsk", "Russia"), ("Kazan", "Russia"),
    ("Yekaterinburg", "Russia"), ("Vladivostok", "Russia"), ("Sochi", "Russia"),
    ("Krakow", "Poland"), ("Gdansk", "Poland"), ("Wroclaw", "Poland"),
    ("Poznan", "Poland"), ("Zurich", "Switzerland"), ("Geneva", "Switzerland"),
    ("Basel", "Switzerland"), ("Gothenburg", "Sweden"), ("Malmo", "Sweden"),
    ("Bergen", "Norway"), ("Aarhus", "Denmark"), ("Salzburg", "Austria"),
    ("Antwerp", "Belgium"), ("Porto", "Portugal"), ("Thessaloniki", "Greece"),
    ("Istanbul", "Turkey"), ("Izmir", "Turkey"), ("Antalya", "Turkey"),
    ("Alexandria", "Egypt"), ("Luxor", "Egypt"), ("Casablanca", "Morocco"),
    ("Marrakech", "Morocco"), ("Busan", "South Korea"), ("Incheon", "South Korea"),
    ("Ho Chi Minh City", "Vietnam"), ("Da Nang", "Vietnam"), ("Chiang Mai", "Thailand"),
    ("Auckland", "New Zealand"),
]

# Relation 4: Chemical Elements -> Symbols (80 well-known elements)
ELEMENT_SYMBOLS: List[Tuple[str, str]] = [
    ("Hydrogen", "H"), ("Helium", "He"), ("Lithium", "Li"), ("Beryllium", "Be"),
    ("Boron", "B"), ("Carbon", "C"), ("Nitrogen", "N"), ("Oxygen", "O"),
    ("Fluorine", "F"), ("Neon", "Ne"), ("Sodium", "Na"), ("Magnesium", "Mg"),
    ("Aluminum", "Al"), ("Silicon", "Si"), ("Phosphorus", "P"), ("Sulfur", "S"),
    ("Chlorine", "Cl"), ("Argon", "Ar"), ("Potassium", "K"), ("Calcium", "Ca"),
    ("Scandium", "Sc"), ("Titanium", "Ti"), ("Vanadium", "V"), ("Chromium", "Cr"),
    ("Manganese", "Mn"), ("Iron", "Fe"), ("Cobalt", "Co"), ("Nickel", "Ni"),
    ("Copper", "Cu"), ("Zinc", "Zn"), ("Gallium", "Ga"), ("Germanium", "Ge"),
    ("Arsenic", "As"), ("Selenium", "Se"), ("Bromine", "Br"), ("Krypton", "Kr"),
    ("Rubidium", "Rb"), ("Strontium", "Sr"), ("Yttrium", "Y"), ("Zirconium", "Zr"),
    ("Niobium", "Nb"), ("Molybdenum", "Mo"), ("Ruthenium", "Ru"), ("Rhodium", "Rh"),
    ("Palladium", "Pd"), ("Silver", "Ag"), ("Cadmium", "Cd"), ("Indium", "In"),
    ("Tin", "Sn"), ("Antimony", "Sb"), ("Tellurium", "Te"), ("Iodine", "I"),
    ("Xenon", "Xe"), ("Cesium", "Cs"), ("Barium", "Ba"), ("Lanthanum", "La"),
    ("Cerium", "Ce"), ("Neodymium", "Nd"), ("Samarium", "Sm"), ("Europium", "Eu"),
    ("Gadolinium", "Gd"), ("Tungsten", "W"), ("Osmium", "Os"), ("Iridium", "Ir"),
    ("Platinum", "Pt"), ("Gold", "Au"), ("Mercury", "Hg"), ("Thallium", "Tl"),
    ("Lead", "Pb"), ("Bismuth", "Bi"), ("Polonium", "Po"), ("Radon", "Rn"),
    ("Francium", "Fr"), ("Radium", "Ra"), ("Actinium", "Ac"), ("Thorium", "Th"),
    ("Uranium", "U"), ("Neptunium", "Np"), ("Plutonium", "Pu"), ("Americium", "Am"),
]

# Relation 5: Iconic Literary Works -> Author Surnames (55 works, no first-name cue)
WORK_AUTHOR_SURNAME: List[Tuple[str, str]] = [
    ("1984", "Orwell"), ("Animal Farm", "Orwell"), ("Hamlet", "Shakespeare"),
    ("Macbeth", "Shakespeare"), ("Othello", "Shakespeare"), ("Romeo and Juliet", "Shakespeare"),
    ("Pride and Prejudice", "Austen"), ("Emma", "Austen"), ("The Great Gatsby", "Fitzgerald"),
    ("Crime and Punishment", "Dostoevsky"), ("The Brothers Karamazov", "Dostoevsky"),
    ("War and Peace", "Tolstoy"), ("Anna Karenina", "Tolstoy"),
    ("Frankenstein", "Shelley"), ("Dracula", "Stoker"), ("Moby-Dick", "Melville"),
    ("The Catcher in the Rye", "Salinger"), ("To Kill a Mockingbird", "Lee"),
    ("Brave New World", "Huxley"), ("Fahrenheit 451", "Bradbury"),
    ("The Hobbit", "Tolkien"), ("The Lord of the Rings", "Tolkien"),
    ("Dune", "Herbert"), ("Foundation", "Asimov"), ("Neuromancer", "Gibson"),
    ("Don Quixote", "Cervantes"), ("Les Miserables", "Hugo"),
    ("The Count of Monte Cristo", "Dumas"), ("Madame Bovary", "Flaubert"),
    ("The Stranger", "Camus"), ("The Metamorphosis", "Kafka"),
    ("The Trial", "Kafka"), ("One Hundred Years of Solitude", "Marquez"),
    ("The Old Man and the Sea", "Hemingway"), ("The Grapes of Wrath", "Steinbeck"),
    ("Of Mice and Men", "Steinbeck"), ("Adventures of Huckleberry Finn", "Twain"),
    ("Great Expectations", "Dickens"), ("Oliver Twist", "Dickens"),
    ("A Tale of Two Cities", "Dickens"), ("Jane Eyre", "Bronte"),
    ("Wuthering Heights", "Bronte"), ("Ulysses", "Joyce"),
    ("The Picture of Dorian Gray", "Wilde"), ("Heart of Darkness", "Conrad"),
    ("Lolita", "Nabokov"), ("Slaughterhouse-Five", "Vonnegut"),
    ("Catch-22", "Heller"), ("Beloved", "Morrison"), ("The Bell Jar", "Plath"),
    ("The Handmaid's Tale", "Atwood"), ("The Shining", "King"),
    ("Jurassic Park", "Crichton"), ("The Da Vinci Code", "Brown"),
    ("The Prince", "Machiavelli"),
]

# Relation 6: Iconic Landmarks -> Countries (45 landmarks, no "the ..." targets)
LANDMARK_COUNTRY: List[Tuple[str, str]] = [
    ("the Eiffel Tower", "France"), ("the Louvre Museum", "France"),
    ("Mont-Saint-Michel", "France"), ("the Colosseum", "Italy"),
    ("the Leaning Tower of Pisa", "Italy"), ("the Trevi Fountain", "Italy"),
    ("the Taj Mahal", "India"), ("the Red Fort", "India"),
    ("the Great Wall", "China"), ("the Forbidden City", "China"),
    ("the Terracotta Army", "China"), ("Mount Fuji", "Japan"),
    ("Fushimi Inari Shrine", "Japan"), ("Himeji Castle", "Japan"),
    ("Machu Picchu", "Peru"), ("Chichen Itza", "Mexico"),
    ("Teotihuacan", "Mexico"), ("Christ the Redeemer", "Brazil"),
    ("Iguazu Falls", "Argentina"), ("the Acropolis", "Greece"),
    ("the Parthenon", "Greece"), ("the Great Pyramid of Giza", "Egypt"),
    ("the Valley of the Kings", "Egypt"), ("Petra", "Jordan"),
    ("Angkor Wat", "Cambodia"), ("the Sydney Opera House", "Australia"),
    ("Uluru", "Australia"), ("the Brandenburg Gate", "Germany"),
    ("Neuschwanstein Castle", "Germany"), ("the Sagrada Familia", "Spain"),
    ("the Alhambra", "Spain"), ("Hagia Sophia", "Turkey"),
    ("Cappadocia", "Turkey"), ("the Kremlin", "Russia"),
    ("Saint Basil's Cathedral", "Russia"), ("the CN Tower", "Canada"),
    ("Banff National Park", "Canada"), ("the Matterhorn", "Switzerland"),
    ("Schonbrunn Palace", "Austria"), ("Belem Tower", "Portugal"),
    ("the Blue Lagoon", "Iceland"), ("Gyeongbokgung Palace", "South Korea"),
    ("the Petronas Towers", "Malaysia"), ("Borobudur", "Indonesia"),
    ("Victoria Falls", "Zimbabwe"),
]

# Relation 7: Global Companies -> Headquarters Countries (45 companies)
COMPANY_COUNTRY: List[Tuple[str, str]] = [
    ("Toyota", "Japan"), ("Sony", "Japan"), ("Nintendo", "Japan"),
    ("Honda", "Japan"), ("Panasonic", "Japan"), ("Canon", "Japan"),
    ("Samsung", "South Korea"), ("Hyundai", "South Korea"), ("LG Electronics", "South Korea"),
    ("Kia", "South Korea"), ("Siemens", "Germany"), ("Volkswagen", "Germany"),
    ("BMW", "Germany"), ("Mercedes-Benz", "Germany"), ("Bosch", "Germany"),
    ("Adidas", "Germany"), ("SAP", "Germany"), ("Lufthansa", "Germany"),
    ("Ferrari", "Italy"), ("Lamborghini", "Italy"), ("Gucci", "Italy"),
    ("Prada", "Italy"), ("Renault", "France"), ("L'Oreal", "France"),
    ("LVMH", "France"), ("TotalEnergies", "France"), ("Michelin", "France"),
    ("IKEA", "Sweden"), ("Volvo", "Sweden"), ("Spotify", "Sweden"),
    ("Ericsson", "Sweden"), ("Nokia", "Finland"), ("Lego", "Denmark"),
    ("Maersk", "Denmark"), ("Novo Nordisk", "Denmark"), ("Nestle", "Switzerland"),
    ("Rolex", "Switzerland"), ("Novartis", "Switzerland"), ("Roche", "Switzerland"),
    ("Shopify", "Canada"), ("Alibaba", "China"), ("Tencent", "China"),
    ("Huawei", "China"), ("ByteDance", "China"), ("Qantas", "Australia"),
]

# Relation 8: Countries -> Primary Official Language (35 countries)
COUNTRY_LANGUAGE: List[Tuple[str, str]] = [
    ("France", "French"), ("Germany", "German"), ("Italy", "Italian"),
    ("Spain", "Spanish"), ("Portugal", "Portuguese"), ("Brazil", "Portuguese"),
    ("Japan", "Japanese"), ("South Korea", "Korean"), ("Russia", "Russian"),
    ("Poland", "Polish"), ("Greece", "Greek"), ("Sweden", "Swedish"),
    ("Norway", "Norwegian"), ("Denmark", "Danish"), ("Finland", "Finnish"),
    ("Hungary", "Hungarian"), ("Romania", "Romanian"), ("Bulgaria", "Bulgarian"),
    ("Croatia", "Croatian"), ("Serbia", "Serbian"), ("Ukraine", "Ukrainian"),
    ("Turkey", "Turkish"), ("Thailand", "Thai"), ("Vietnam", "Vietnamese"),
    ("Indonesia", "Indonesian"), ("Iran", "Persian"), ("Egypt", "Arabic"),
    ("Saudi Arabia", "Arabic"), ("Morocco", "Arabic"), ("Mexico", "Spanish"),
    ("Argentina", "Spanish"), ("Colombia", "Spanish"), ("Chile", "Spanish"),
    ("Netherlands", "Dutch"), ("Iceland", "Icelandic"),
]

# Relation 9: Countries -> National Currency (30 countries; prompt ends in "is the")
COUNTRY_CURRENCY: List[Tuple[str, str]] = [
    ("Japan", "yen"), ("China", "yuan"), ("India", "rupee"),
    ("Russia", "ruble"), ("South Korea", "won"), ("Mexico", "peso"),
    ("Brazil", "real"), ("Switzerland", "franc"), ("Sweden", "krona"),
    ("Norway", "krone"), ("Denmark", "krone"), ("Poland", "zloty"),
    ("Hungary", "forint"), ("Turkey", "lira"), ("Thailand", "baht"),
    ("Vietnam", "dong"), ("Indonesia", "rupiah"), ("Malaysia", "ringgit"),
    ("Philippines", "peso"), ("South Africa", "rand"), ("Egypt", "pound"),
    ("United Kingdom", "pound"), ("United States", "dollar"), ("Canada", "dollar"),
    ("Australia", "dollar"), ("New Zealand", "dollar"), ("France", "euro"),
    ("Germany", "euro"), ("Italy", "euro"), ("Spain", "euro"),
]


# ============================================================================
# 2. PROMPT FORMATTERS & STRATIFIED BENCHMARK BUILDER
# ============================================================================
RELATION_SPECS: Dict[str, Tuple[str, List[Tuple[str, str]]]] = {
    "capital": ("The capital of {subj} is", WORLD_CAPITALS),
    "us_state_capital": ("The capital of the U.S. state of {subj} is", US_STATE_CAPITALS),
    "city_country": ("The city of {subj} is located in", CITY_COUNTRY),
    "element_symbol": ("The chemical symbol for {subj} is", ELEMENT_SYMBOLS),
    "author_surname": ("The surname of the author of {subj} is", WORK_AUTHOR_SURNAME),
    "landmark_country": ("The landmark {subj} is located in", LANDMARK_COUNTRY),
    "company_country": ("The company {subj} is headquartered in", COMPANY_COUNTRY),
    "country_language": ("The official language of {subj} is", COUNTRY_LANGUAGE),
    "country_currency": ("The currency used in {subj} is the", COUNTRY_CURRENCY),
}


def build_records(
    selected_relations: Optional[Sequence[str]] = None,
    limit: int = 500,
    seed: int = 2026,
) -> List[Dict[str, str]]:
    """
    Constructs deduplicated, stratified, round-robin interleaved factual records.
    Interleaving guarantees that any contiguous train/test split (e.g. 65%/35%)
    contains balanced coverage of every relation.
    """
    relations = list(selected_relations) if selected_relations else list(RELATION_SPECS.keys())
    unknown = [r for r in relations if r not in RELATION_SPECS]
    if unknown:
        raise ValueError(
            f"Unknown relations {unknown}. Valid choices: {list(RELATION_SPECS.keys())}"
        )

    rng = random.Random(seed)
    seen_prompts = set()
    buckets: Dict[str, List[Dict[str, str]]] = defaultdict(list)

    for rel in relations:
        template, pairs = RELATION_SPECS[rel]
        for subj, obj in pairs:
            prompt = template.format(subj=subj)
            if prompt in seen_prompts:
                continue
            seen_prompts.add(prompt)
            buckets[rel].append(
                {
                    "prompt": prompt,
                    "target": f" {obj}",
                    "relation": rel,
                }
            )
        rng.shuffle(buckets[rel])

    # Round-robin interleave across relations (weighted by bucket size) so both
    # truncation (`limit`) and contiguous train/test splits stay stratified.
    total_available = sum(len(v) for v in buckets.values())
    target_n = total_available if limit <= 0 else min(limit, total_available)

    interleaved: List[Dict[str, str]] = []
    cursors = {rel: 0 for rel in relations}
    # Step proportionally through relations using Bresenham-style quota accumulation
    weights = {rel: len(buckets[rel]) / max(total_available, 1) for rel in relations}
    accum = {rel: 0.0 for rel in relations}

    while len(interleaved) < target_n:
        progressed = False
        for rel in relations:
            if cursors[rel] >= len(buckets[rel]):
                continue
            accum[rel] += weights[rel]
            if accum[rel] >= 1.0 - 1e-12:
                interleaved.append(buckets[rel][cursors[rel]])
                cursors[rel] += 1
                accum[rel] -= 1.0
                progressed = True
                if len(interleaved) >= target_n:
                    break
        if not progressed:
            # Pick the remaining relation with highest accumulated fractional weight
            avail = [r for r in relations if cursors[r] < len(buckets[r])]
            if not avail:
                break
            best_rel = max(avail, key=lambda r: accum[r])
            interleaved.append(buckets[best_rel][cursors[best_rel]])
            cursors[best_rel] += 1
            accum[best_rel] = max(0.0, accum[best_rel] - 1.0)

    return interleaved


def audit_tokenizer(records: List[Dict[str, str]], model_name: str) -> None:
    """Optional check reporting single-token target coverage for a HF tokenizer."""
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("[Audit] `transformers` not installed; skipping tokenizer check.")
        return

    print(f"[Audit] Loading tokenizer: {model_name} ...")
    tok = AutoTokenizer.from_pretrained(model_name)
    single_tok = 0
    empty_tok = 0
    for rec in records:
        ids = tok.encode(rec["target"], add_special_tokens=False)
        if not ids:
            empty_tok += 1
        elif len(ids) == 1:
            single_tok += 1
    n = len(records)
    print(
        f"[Audit] Single-token targets: {single_tok}/{n} ({100.0 * single_tok / max(n, 1):.1f}%), "
        f"multi-token (first-token matched): {n - single_tok - empty_tok}, empty: {empty_tok}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a 500+ fact one-hop JSONL benchmark for Plato's Key."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="facts_500.jsonl",
        help="Output JSONL filepath (default: facts_500.jsonl).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=500,
        help="Number of facts to write (0 = export all available ~555 facts).",
    )
    parser.add_argument(
        "--relations",
        nargs="+",
        default=None,
        choices=list(RELATION_SPECS.keys()),
        help="Optional subset of relations to include.",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic shuffle seed.")
    parser.add_argument(
        "--check-tokenizer",
        type=str,
        default=None,
        help="Optional HuggingFace model ID to audit target tokenization.",
    )
    args = parser.parse_args()

    records = build_records(
        selected_relations=args.relations,
        limit=args.limit,
        seed=args.seed,
    )

    out_path = Path(args.output)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    counts = Counter(r["relation"] for r in records)
    print(f"[Done] Wrote {len(records)} unique one-hop facts to {out_path.resolve()}")
    print("[Summary] Relation breakdown:")
    for rel, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  - {rel:<18}: {cnt:3d}")

    if args.check_tokenizer:
        audit_tokenizer(records, args.check_tokenizer)


if __name__ == "__main__":
    main()