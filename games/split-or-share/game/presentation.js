export default {
  "theme": {
    "scene": "desks",
    "instrument": "rotor",
    "signal": "flag",
    "texture": "flat",
    "camera": "Front view of one row of desks: reader desks on the left, writer desks on the right, a notes belt between them."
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
            "maximum": 16
          },
          "periods": {
            "type": "integer",
            "minimum": 1,
            "maximum": 16
          },
          "stage": {
            "enum": [
              "decide"
            ]
          },
          "mode": {
            "enum": [
              "split",
              "share"
            ]
          },
          "instrument": {
            "type": "number",
            "minimum": 0,
            "maximum": 12
          },
          "ready": {
            "type": "number"
          },
          "landed": {
            "type": "number"
          },
          "mix": {
            "type": "number",
            "minimum": 0,
            "maximum": 1
          },
          "reading": {
            "type": "number"
          },
          "strain": {
            "type": "number"
          },
          "idle": {
            "type": "number"
          },
          "news": {
            "type": "string"
          },
          "ahead": {
            "type": "string"
          },
          "pipe": {
            "type": "array",
            "items": {
              "type": "number"
            }
          },
          "tolerance": {
            "type": "number"
          },
          "target": {
            "type": "number"
          },
          "strainCap": {
            "type": "number"
          },
          "idleCap": {
            "type": "number"
          },
          "neutral": {
            "type": "number"
          },
          "projection": {
            "type": "object",
            "properties": {
              "reading": {
                "type": "number"
              },
              "strain": {
                "type": "number"
              },
              "idle": {
                "type": "number"
              }
            },
            "required": [
              "reading",
              "strain",
              "idle"
            ]
          }
        },
        "required": [
          "period",
          "periods",
          "stage",
          "mode",
          "instrument",
          "ready",
          "landed",
          "mix",
          "reading",
          "strain",
          "idle",
          "news",
          "ahead",
          "pipe",
          "tolerance",
          "target",
          "strainCap",
          "idleCap",
          "neutral",
          "projection"
        ]
      },
      "actionSpace": {
        "cut-2": {},
        "cut-1": {},
        "hold": {},
        "add-1": {},
        "add-2": {},
        "go-share": {},
        "go-split": {}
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
          "id": "split-or-share",
          "description": "Match reader and writer machines to the traffic mix, knowing role changes land late.",
          "eval": {
            "split": "heldout",
            "scenario": "solo",
            "metrics": [
              "success",
              "score",
              "idle"
            ]
          },
          "leakCheck": "Change future traffic, seed and RNG without changing the public view."
        }
      ]
    }
  },
  "tutorial": {
    "version": 1,
    "goal": "goal",
    "steps": [
      {
        "action": "add-1",
        "prompt": "first",
        "confirm": "confirm"
      },
      {
        "action": "add-1",
        "prompt": "next",
        "confirm": "openingDone"
      }
    ]
  }
}
