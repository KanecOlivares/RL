docs/
│   ├── stage-1-environment.md
│   ├── stage-2-agent.md
│   ├── stage-3-training.md
│   └── stage-4-evaluation.md


Research & data collection
Define simulation parameters
Verify AquaCrop capabilities
Define environment mechanics
Define RL specifications
Finalize Stage 1 Markdown
Implement environment
Test and validate
Stage 2 — PPO Agent

# Stage 1
Dataset: 
  - Historical Weather data on Yuma, Arizona
  - Training validation and testing

Simulation paramters 
  - Soil type and water holding capacity 
  - field 

  ## For letteuce params
  https://extension.arizona.edu/publication/estimating-crop-evapotranspiration-using-lettuce-crop-coefficients-irrigation?utm_source=chatgpt.com

  ## For Soil Characteristcs
  https://websoilsurvey.nrcs.usda.gov/app/?utm_source=chatgpt.com

  ## Scope
  I would consider Stage 1 complete once we can manually apply irrigation actions, simulate an entire growing cycle, observe changes in soil moisture and biomass, and verify that the rewards behave as intended.

  ## Running tests 
  source .venv/bin/activate
  python -m pytest -v



We initially wanted to investigate whether reinforcement learning could reduce irrigation without sacrificing plant growth. Through experimentation, we discovered that reducing water consumption and preserving simulated biomass did not necessarily mean maintaining the same level of plant health. This revealed the importance of reward design, evaluation metrics, and simulation assumptions when developing reinforcement learning systems.