export default {
  "theme": {
    "scene": "orchard",
    "instrument": "rotor",
    "signal": "flag",
    "texture": "flat",
    "camera": "Cutaway across orchard beds, roof vents and an exposed air duct."
  },
  "manifest": {
    "id": "split-or-share",
    "version": "0.1.0",
    "env": {
      "version": 1,
      "observationSpace": {
        "type": "object",
        "properties": {
          "period": {
            "type": "integer",
            "minimum": 1,
            "maximum": 12
          },
          "periods": {
            "type": "integer",
            "minimum": 1,
            "maximum": 12
          },
          "stage": {
            "enum": [
              "decide",
              "press"
            ]
          },
          "instrument": {
            "type": "number",
            "minimum": 0,
            "maximum": 12
          },
          "reading": {
            "type": "number"
          },
          "core": {
            "type": "number"
          },
          "strain": {
            "type": "number"
          },
          "expectations": {
            "type": "number"
          },
          "tolerance": {
            "type": "number"
          },
          "target": {
            "type": "number"
          },
          "strainTarget": {
            "type": "number"
          },
          "strainCap": {
            "type": "number"
          },
          "trustFloor": {
            "type": "number"
          },
          "neutral": {
            "type": "number"
          },
          "activity": {
            "type": "number"
          },
          "credibility": {
            "type": "number",
            "minimum": 0,
            "maximum": 100
          },
          "promise": {
            "enum": [
              "none",
              "tighten",
              "steady",
              "ease"
            ]
          },
          "news": {
            "enum": [
              "open",
              "quiet",
              "sunbreak",
              "warm-roof",
              "delivery",
              "delivery-late",
              "cold-front"
            ]
          },
          "pipe": {
            "type": "array",
            "items": {
              "type": "number",
              "minimum": -0.5,
              "maximum": 0.5
            },
            "maxItems": 4
          },
          "projection": {
            "type": "object",
            "properties": {
              "reading": {
                "type": "number"
              },
              "strain": {
                "type": "number"
              }
            }
          }
        }
      },
      "actionSpace": {
        "cut-50": {},
        "cut-25": {},
        "hold": {},
        "hike-25": {},
        "hike-50": {},
        "say-tighten": {},
        "say-steady": {},
        "say-ease": {},
        "no-comment": {}
      },
      "seats": {
        "mode": "turn",
        "ids": [
          "player"
        ]
      },
      "tasks": {
        "difficulties": [
          0,
          1,
          2,
          3
        ],
        "defaultDifficulty": 2,
        "scenarios": [
          "solo"
        ],
        "splits": {
          "train": {
            "from": 100000,
            "to": 199999
          },
          "heldout": {
            "from": 400000,
            "to": 499999
          },
          "showcase": {
            "from": 700000,
            "to": 709999
          }
        }
      },
      "capabilities": [
        {
          "id": "lagged-stabilisation",
          "description": "Read the delayed instrument effects and steer the site inside the handover limits.",
          "eval": {
            "split": "heldout",
            "scenario": "solo",
            "metrics": [
              "success",
              "score",
              "credibility"
            ]
          },
          "leakCheck": "Change future incidents, seed and RNG without changing the public view."
        }
      ]
    }
  },
  "tutorial": {
    "version": 1,
    "goal": "goal",
    "steps": [
      {
        "action": "hike-25",
        "prompt": "first",
        "confirm": "confirm"
      },
      {
        "action": "say-tighten",
        "prompt": "next",
        "confirm": "openingDone"
      }
    ]
  }
}
