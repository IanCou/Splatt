# Splatt

**Turn a phone video of a job site into a 3D scene you can search and check for safety hazards.**

Walk a construction site with your phone and upload the video. Splatt rebuilds the space in 3D, works out where the people, equipment and materials are, and lets you ask about it in plain English: *"where is the forklift near the exit?"* or *"what safety risks are on this site?"* The safety answers are grounded in a real construction-safety manual, not only the model's opinion.

Hackathon project; won a $1K prize. [Devpost write-up →](https://devpost.com/software/splatt-72dxb8)

## What it does

- **3D from ordinary video.** No scanner or drone. The video becomes a Gaussian splat you can fly through in the browser.
- **Knows where things are.** Objects and activity seen in the video are placed in the 3D scene and tracked over time.
- **Search by asking.** Natural-language questions across one walkthrough or a whole group of them.
- **Flags hazards.** Spots issues like pedestrians near moving forklifts or missing PPE, with answers backed by safety guidance.
- **Maps the walk.** Shows the camera path and object positions alongside the 3D view.

## How it works

1. **Reconstruct.** A GPU worker turns the video into a 3D Gaussian splat and recovers where the camera was at each moment.
2. **Understand.** Gemini looks at frames from the video and describes the objects and activity it sees, and where they are relative to the camera.
3. **Place.** Combining the two puts every detection at a real position in the scene.
4. **Ask.** Descriptions are stored with embeddings so questions can be matched against them, and safety questions also pull from a construction-safety manual.

Built with Next.js, FastAPI, nerfstudio, Gemini, LangChain and Supabase.

**Architecture, API, and how to run it locally: [docs/TECHNICAL.md](docs/TECHNICAL.md).**

## Team

Built by [@IanCou](https://github.com/IanCou), [@Chrovo](https://github.com/Chrovo), [@Darksharkthe1st](https://github.com/Darksharkthe1st), [@beabravedude](https://github.com/beabravedude) and [@innovateshah](https://github.com/innovateshah).
