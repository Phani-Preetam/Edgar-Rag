"""Settings, the variables to extract, and hand-checked ground truth.

Kept in one small file so the whole project is easy to read. Everything here was
read off AIG's FY2019 Form 10-K (edgar-corpus, CIK 5272).
"""

DATASET = "eloukas/edgar-corpus"
CIK = 5272
YEARS = [2019, 2018, 2020]                       
RAW_CACHE = "data/aig_5272_10k.json"

MODEL = "claude-sonnet-5"
MAX_TOKENS = 1200
TOP_K = 6                                         # chunks sent to the model per variable
NUMERIC_TOLERANCE = 0.01                          # 1% relative tolerance for numbers

# 3 numeric + 2 categorical variables, 5 values each (25 total).
# `query` drives retrieval; `keys` are the five observation labels we expect.
VARIABLES = [
    {
        "name": "gi_ratios_2019", "type": "numeric",
        "query": "general insurance results loss ratio acquisition expense combined ratio",
        "keys": ["Loss ratio", "Acquisition ratio", "General operating expense ratio",
                 "Expense ratio", "Combined ratio"],
        "instruction": ("From AIG's General Insurance RESULTS table, each ratio row shows "
                        "three numbers for fiscal years 2019, 2018 and 2017 in that order. "
                        "Return the 2019 value (the FIRST number) for each of these ratios: "
                        "Loss ratio, Acquisition ratio, General operating expense ratio, "
                        "Expense ratio, Combined ratio."),
    },
    {
        "name": "gi_ratios_2018", "type": "numeric",
        "query": "general insurance results loss ratio acquisition expense combined ratio prior year",
        "keys": ["Loss ratio", "Acquisition ratio", "General operating expense ratio",
                 "Expense ratio", "Combined ratio"],
        "instruction": ("From AIG's General Insurance RESULTS table, each ratio row shows "
                        "three numbers for fiscal years 2019, 2018 and 2017 in that order. "
                        "Return the 2018 value (the SECOND number) for each of these ratios: "
                        "Loss ratio, Acquisition ratio, General operating expense ratio, "
                        "Expense ratio, Combined ratio."),
    },
    {
        "name": "property_counts", "type": "numeric",
        "query": "properties offices in the united states foreign countries own buildings",
        "keys": ["U.S. offices", "foreign offices", "foreign countries",
                 "owned U.S. office buildings", "foreign countries with owned offices"],
        "instruction": ("From the Properties section, return these five counts: number of "
                        "offices in the United States; number of offices in foreign countries; "
                        "number of foreign countries with offices; number of owned office "
                        "buildings in the U.S.; number of foreign countries where General "
                        "Insurance owns offices."),
    },
    {
        "name": "operating_segments", "type": "categorical",
        "query": "operating segments north america international individual group retirement life insurance",
        "keys": ["North America", "International", "Individual Retirement",
                 "Group Retirement", "Life Insurance"],
        "instruction": ("List five of AIG's operating segments (the sub-segments under General "
                        "Insurance and Life and Retirement), e.g. North America, International, "
                        "Individual Retirement, Group Retirement, Life Insurance."),
    },
    {
        "name": "owned_office_countries", "type": "categorical",
        "query": "general insurance own offices foreign countries including bermuda japan mexico",
        "keys": ["Bermuda", "Ecuador", "Japan", "Mexico", "the UK"],
        "instruction": ("The Properties section names foreign countries where AIG's General "
                        "Insurance companies own offices ('... including ...'). List five of "
                        "those named countries."),
    },
]

# variable name -> {observation label: expected value}
GROUND_TRUTH = {
    "gi_ratios_2019": {"Loss ratio": 65.2, "Acquisition ratio": 21.8,
                       "General operating expense ratio": 12.6, "Expense ratio": 34.4,
                       "Combined ratio": 99.6},
    "gi_ratios_2018": {"Loss ratio": 75.7, "Acquisition ratio": 21.7,
                       "General operating expense ratio": 14.0, "Expense ratio": 35.7,
                       "Combined ratio": 111.4},
    "property_counts": {"U.S. offices": 167, "foreign offices": 342, "foreign countries": 54,
                        "owned U.S. office buildings": 14,
                        "foreign countries with owned offices": 12},
    "operating_segments": {k: k for k in ["North America", "International",
                                          "Individual Retirement", "Group Retirement",
                                          "Life Insurance"]},
    "owned_office_countries": {k: k for k in ["Bermuda", "Ecuador", "Japan", "Mexico", "the UK"]},
}
