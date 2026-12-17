### Hubble diagrams
We provide two Hubble diagrams. 

The COSMO Hubble diagram: Nominal unanchored Hubble diagram.

The ANCHOR Hubble diagram: Does not include peculiar velocity corrections on MU, and is intended to be calibrated to Cephieds. When using the Hubble diagram, a z>0.0233 cut should be applied. 

Each Hubble diagram is provided in two forms.
The first includes only essential information for cosmology (`_HD.csv`) and the second includes additional metadata from the analysis (`_HD_MetaData.csv`).

Using the metadata, SN distances are calculated as:

`MU` $=$ -2.5log$`_{10}`$(x0) $`~+~\alpha`$x1 $`~-~\beta`$c$`~\pm~\gamma/2~-~`$biasCor_mu$`~-~M_{0~\mathrm{avg}}`$

**_HD.csv**

- `CID` - Candidate ID
- `IDSURVEY` - See below for a mapping between ID number and survey name
- `zHD` - Hubble Diagram Redshift (with CMB and VPEC corrections)
- `zHEL` - Heliocentric Redshift
- `mb_corr` - Tripp1998 corrected/standardized mB magnitudes 
- `MU` - SN distances (assuming H0 of 70)
- `MUERR` - SN distance uncertainties

**_HD_MetaData.csv**

- `CID` - Candidate ID
- `IDSURVEY` - See below for a mapping between ID number and survey name
- `zHD` - Hubble Diagram Redshift (with CMB and VPEC corrections)
- `zHDERR` - Hubble Diagram Redshift Uncertainty
- `zCMB` - CMB Corrected Redshift
- `zCMBERR` - CMB Corrected Redshift Uncertainty
- `zHEL` - Heliocentric Redshift
- `zHELERR` - Heliocentric Redshift Uncertainty
- `MU` - SN distances (assuming H0 of 70)
- `PROB_SNNV19` - Prob of being Ia from SuperNNova trained on sims generated using core-collapse templates from Vincenzi et al 2019 (Nominal)
- `PROB_SNNDESCC` - Prob of being Ia from SuperNNova trained on sims generated using core-collapse templates from Jones et al 2017
- `PROB_SNNJ17` - Prob of being Ia from SuperNNova trained on sims generated using core-collapse templates from DES data
- `PROB_SCONE` - Prob of being Ia from SCONE trained on sims generated using core-collapse templates Vincenzi et al 2019
- `PROB_SNIRFV19` - Prob of being Ia from SNIRF trained on sims generated using core-collapse templates from Vincenzi et al 2019
- `PROBCC_BEAMS` - BEAMS Prob of being core-collapse (see eq. 6 in Vincenzi et al 2024)
- `c` - SALT3 color
- `cERR` - SALT3 color uncertainty
- `x1` - SALT3 stretch
- `x1ERR` - SALT3 stretch uncertainty
- `mB` - SALT3 uncorrected brightness
- `mBERR` - SALT3 uncorrected brightness uncertainty
- `mB_corr` - Tripp1998 corrected/standardized mB magnitudes
- `x0` - SALT3 light curve amplitude where $m_x = -2.5\mathrm{log}_{10}(x0)$ used in the modified Tripp equation
- `x0ERR` - SALT3 light curve amplitude uncertainty
- `COV_x1_c` - SALT3 fit covariance between x1 and c
- `COV_x1_x0` - SALT3 fit covariance between x1 and x0
- `COV_c_x0` - - SALT3 fit covariance between c and x0
- `HOST_RA` - Host Galaxy RA
- `HOST_DEC` - Host Galaxy DEC
- `HOST_ANGSEP` - Angular separation between SN and host (arcsec)
- `VPEC` - Peculiar velocity (km/s)
- `VPECERR` - Peculiar velocity uncertainty (km/s)
- `MWEBV` - Milky Way E(B-V)
- `HOST_LOGMASS` - Host Galaxy Log Stellar Mass
- `PKMJD` - Fit Peak Date
- `PKMJDERR`  - Fit Peak Date Uncertainty
- `NDOF` - Number of degrees of freedom in SALT3 fit
- `FITCHI2` - SALT3 fit chi squared
- `FITPROB` - SNANA Fitprob
- `biasCor_mu` - Bias correction applied to brightness m_b
- `biasCorErr_mu`  - Uncertainty on bias correction applied to brightness m_b
- `biasCor_mu_COVSCALE` - Reduction in uncertainty due to selection effects (multiplicative)
- `biasCor_mu_COVADD`  - Uncertainty floor as given by the intrinsic scatter model (added in quadrature)
- 'SN_RA' - SN RA
- 'SN_DEC' - SN DEC

### Global Parameters ###
For the nominal, COSMO HD: 
- $\alpha =  0.15927 \pm 0.00298$ 
- $\beta = 3.08415 \pm 0.02950$
- $\gamma = 0.04039 \pm 0.00597$
- $M_{0~\mathrm{avg}} = -29.96070$

For the ANCHOR HD: 
- $\alpha =  0.15896 \pm 0.00298$ 
- $\beta = 3.08355 \pm 0.02936$
- $\gamma = 0.04045 \pm 0.00592$
- $M_{0~\mathrm{avg}} = -29.96047$

Note, these global parameters are determined from the likelihood analysis of all the SNe on the Hubble diagram.


### Inverse covariance matrix ###
The inverse statistical+systematic covariance matrices (in upper traingular form) is provided in _covtot_inv_000.npz

See the likelihood function in folder 4_COSMOLOGY to see how the likelihood is built using SN distances (MU in _HD.csv), and the covariance matrix.


### Survey ID map ###
```
SURVEY_ID_MAP = {
    61: "CFA1",  
    62: "CFA2",  
    63: "CFA3S",  
    64: "CFA3K",
    65: "CFA4p1", 
    66: "CFA4p2",
    5:  "CSP",   
    150: "FOUNDATION",
    1:  "SDSS",  
    15: "PS1MD",  
    4: "SNLS",  
    10: "DES",
    106: "CANDELS", 
    100: "HST_TREASURY", 
    101: "SNAP", 
    57: "KAITM",  
    51: "KAIT",  
    56: "SWIFT",  
    18: "ASASSN",
    50: "assorted LOWZ",
}
```
