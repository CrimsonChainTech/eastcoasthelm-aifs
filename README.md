# EastCoast Helm — ECMWF AIFS & AIFS Single Wave Slicer (Maine to Key West)

Serverless **$0/month** GitHub Actions slicer that pulls real-time **ECMWF AIFS Single (`stream=oper`)** and **ECMWF AIFS Single Wave (`stream=wave`)** Open Data (CC BY 4.0) 4x daily, crops the entire U.S. Atlantic corridor (`23.5°N–45.5°N`, `82.5°W–65.0°W`), and publishes tiny mobile-ready JSON files (`~3 KB` per station, `~15 KB` gzipped per 1° offshore strip).

## 3-Minute Setup (Zero Paid Servers, Zero API Keys Needed)

1. **Create a new Public GitHub Repository** named `eastcoasthelm-aifs` (keeping this data slicer in its own public repo gives **unlimited free GitHub Actions minutes** while your Android app repo stays private).
2. **Push these files** to the `main` branch.
3. **Enable GitHub Pages:**
   - Open your repo on GitHub -> **Settings** -> **Pages**.
   - Under **Build and deployment -> Source**, select **GitHub Actions**.
4. **Run Your First Slice Now:**
   - Click the **Actions** tab -> **Slice East Coast ECMWF AIFS & AIFS Wave** -> **Run workflow**.
   - In ~90 seconds your live feed will be online at:
     `https://<your-github-username>.github.io/eastcoasthelm-aifs/v1`
5. **Connect to EastCoast Helm (v34+):**
   - Either point a free DNS `CNAME` record `aifs.crimsonchaintech.com` -> `<your-github-username>.github.io` (and set Custom Domain `aifs.crimsonchaintech.com` in GitHub Pages Settings -> Enforce HTTPS) so **all** users get AIFS automatically out of the box, **OR**
   - Paste `https://<your-github-username>.github.io/eastcoasthelm-aifs/v1` into **Boat & Alerts -> ECMWF AIFS Cloud Feed** on your phone to test immediately.

## Optional: Upgrade to Cloudflare R2 for Commercial Scale (10M Free Reads/mo, $0 Egress)

Whenever your Google Play user base grows, create a free Cloudflare R2 bucket, attach custom domain `aifs.crimsonchaintech.com`, and add four repository secrets under **Settings -> Secrets and variables -> Actions**:
- `R2_ACCOUNT_ID`
- `R2_ACCESS_KEY_ID`
- `R2_SECRET_ACCESS_KEY`
- `R2_BUCKET`

The exact same workflow will automatically dual-publish every 6-hour AIFS run to Cloudflare R2.

## Attribution & License
Forecast data is sourced from [ECMWF Open Data](https://www.ecmwf.int/en/forecasts/datasets/open-data) (`AIFS Single` Set IX & `AIFS Single Wave` Set XII) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Output JSON is cropped to the U.S. East Coast and unit-converted to knots, degrees Fahrenheit, hPa, and feet.
