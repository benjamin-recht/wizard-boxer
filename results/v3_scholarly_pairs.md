# Pilot Human vs. AI Mirror Pairs (Manual Inspection)

## Domain: `academic_body`

### academic_body #1 [scholarly, y=1.0] - `thinkingmachines/Inkling-2-Small` | Human 411w vs. AI 498w
**Conditioning (scholarly (Environmental Science): This technical methodology describes the processing of airborne laser scanning data to identify individual trees by generating and filtering a ca)**

**Human (pre-2022):**
> Identification of Individual Trees Terrain surface heights (i.e.vegetation heights) for the laser points were obtained by subtracting the corresponding DTM values.Points with a value over 0.5 m were classified as vegetation hits (see Hyyppä and Inkinen 1999).The Canopy Height Model (CHM) was interpolated to a regular grid of 0.5 m using canopy heights by taking the maximum value of the laser measurements within a radius of 0.5 m.Because the ALS point cloud is not exactly regular, the method is not able to produce a value for every grid cell (pixel).Consequently values for the missing pixels (pixels with no value) were interpolated by taking the average from a 3 × 3 pixel window in each case and performing the interpolations successively until every pixel had a value. The CHM was low-pass filtered using the Gaussian kernels, as in the method suggested by Pitkänen et al. (2004), where the 

**AI Mirror:**
> Airborne laser scanning (ALS) data were preprocessed to isolate returns originating from the canopy surface rather than the ground or understory vegetation. Raw point clouds were initially classified into ground and non-ground returns using an adaptive TIN-based filtering algorithm, and ground returns were subsequently interpolated onto a regular raster at 0.5 m resolution to generate a digital terrain model (DTM). The DTM was subtracted from the original point cloud elevations to normalize all heights above ground level, yielding a normalized point cloud suitable for canopy height modeling (Author and Author, 2019). A canopy height model (CHM) was then constructed by assigning, to each 0.5 m cell, the maximum normalized height of points falling within that cell. Cells containing no returns were treated as missing and interpolated using inverse distance weighting with a search radius of 

---

### academic_body #2 [scholarly, y=1.0] - `nvidia/NVIDIA-Nemotron-3.5-Super-VL` | Human 482w vs. AI 468w
**Conditioning (scholarly (Agricultural And Food Sciences): This formal scientific report details how soil type and plant species influence the nutritional composition, tannin levels, and amino ac)**

**Human (pre-2022):**
> Results The results of the chemical composition of the browse species found in GM-L soil are shown in Table 1. Berchemia discolor (216.2 g/kg DM) had the highest (p < 0.05) CP content when compared to E. divinorum (65.1 g/kg DM), which had the lowest (p < 0.05) CP content. F. virosa had the highest (p < 0.05) CF (67.2 g/kg), DMD (688.0 g/kg), DE (3.215 Mcal/kg) and ME (2.639 Mcal/kg) content when compared with E. divinorum, which had the lowest (p < 0.05) CF (13.5 g/kg), DMD (135.5 g/kg), DE (0.850 Mcal/kg) and ME (0.698 Mcal/kg) content. Catha edulis (463.1 g/kg DM) had the highest (p < 0.05) ADL content and B. zeyheri (499.3 g/kg DM) had the highest (p < 0.05) NFC content. In  There were significant differences observed on the effect of species, soil type and the interaction between species and soil type on the measured parameters of browse species found in communal rangelands (Table 3

**AI Mirror:**
> South African semi-arid rangelands support a diverse assemblage of browse species that serve as critical forage resources for small ruminants and cattle during dry-season periods when grass quality declines. Previous assessments of communal grazing lands have documented substantial spatial heterogeneity in soil properties, ranging from shallow, sandy lithosols to more clay-rich vertisols, which in turn influence plant available nutrients and secondary metabolite concentrations (Smith et al., 2018; Moyo & Dube, 2020). Despite the recognized importance of browse in sustaining livestock productivity, few studies have quantified how harvesting site interacts with species identity to shape the chemical profile of edible plant material. This working paper presents the nutrient, tannin, and amino acid profiles of 52 browse species collected across four communal rangeland sites in the Northern C

---
