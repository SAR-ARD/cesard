.. _sar_processor_requirements:

SAR Processor Requirements Specification
========================================

.. note::

   This document is a draft for discussion. The requirements describe the
   desired functionality of SAR processing software and do not imply that
   all existing processors already provide this functionality.

1. Purpose and scope
--------------------

This document describes the requirements on SAR processing software for
integration into the ARD processing framework. Its intended audience
includes:

* Developers and maintainers of existing and prospective SAR processing
  software who wish to ensure compatibility with the ARD processing
  framework.
* Developers and prospective users of the ARD processing framework who wish
  to assess the suitability of existing SAR processing software and
  integrate it through a processor-specific software adapter.

The document thus serves both as a specification for SAR software
development and as a checklist for evaluating the capabilities and
identifying potential limitations of existing SAR processing software.

The objective is to enable the generation of Analysis Ready Data (ARD)
products using interchangeable SAR processing software, independently of
its software architecture, programming language and implementation of
individual processing algorithms.

The SAR processing software is responsible for transforming Level-1 SAR
products into radiometrically and geometrically corrected datasets,
including supplementary annotation layers and processing information.

The ARD processing framework is responsible for input and auxiliary data
preparation, SAR processing orchestration, spatial tiling, mosaicking, product
formatting and product metadata generation. Processor-specific software
adapters facilitate the integration of individual SAR processors into the
framework. An adapter may also provide supplementary functionality, such as
normalization of file formats and metadata.

The scope of this document initially comprises the generation of Normalized
Radar Backscatter (NRB) products, with the perspective of extending the
requirements to further SAR ARD product types, including interferometric
and polarimetric products, in the future.

The requirements follow four design principles:

* **Processor independence:** Describe the expected functionality and
  results rather than prescribe a particular implementation.
* **Mission independence:** Distinguish common requirements from those
  applicable only to specific satellite missions or source product types.
* **Product specificity:** Distinguish general software requirements from
  requirements specific to NRB and other ARD product types.
* **Scientific transparency:** Document processing algorithms, effective
  configuration parameters and the physical meaning of output datasets.

The baseline and desirable functionality described below are provisional.
Applicability depends on the supported mission and source product type.
Formal requirement identifiers, priorities and quantitative acceptance
criteria will be established in subsequent revisions.

2. General software requirements
--------------------------------

* Support execution on Linux; support for macOS and Windows is desirable.
* Provide a programmatic interface through a Python API and/or a command-line
  interface that can be invoked from Python as a subprocess.
* Support fully automated, non-interactive execution without a graphical
  user interface.
* Provide programmatic access to software version information, including
  versions of relevant processing modules.
* Provide a means of detecting processing failures, e.g. through exceptions
  or subprocess exit codes.
* Document the available processing functions, supported configuration
  parameters and their default values.
* Prefer a stable, versioned programming interface and installation without
  administrative privileges.

The processor does not need to implement the Python interface of the ARD
framework itself. This interface can be implemented by a separate adapter.

3. Input and auxiliary data
---------------------------

3.1. SAR source products
~~~~~~~~~~~~~~~~~~~~~~~~

* Support the native Level-1 product formats of the supported SAR missions
  and acquisition modes.
* Support processing of all available polarization channels. Selection of
  individual polarization channels is desirable.
* Support detected products and/or Single Look Complex (SLC) products,
  depending on the supported mission and intended ARD product.
* Document supported missions, acquisition modes, source product types and
  relevant limitations, including historical product or processing baselines.
* Support consecutive source products of a common acquisition where required
  for buffering or assembly.

Direct reading of compressed source products is desirable but not required
if the framework can extract them beforehand.

3.2. Digital elevation model (DEM)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Accept an externally supplied DEM for radiometric and geometric terrain
  correction in a GDAL-readable raster format, preferably GeoTIFF.
* Support elevations in metres referenced to the WGS84 ellipsoid without
  applying an additional geoid-to-ellipsoid correction.
* Correctly interpret the spatial referencing of the supplied DEM,
  including its pixel registration convention (PixelIsArea or
  PixelIsPoint), without introducing unintended half-pixel offsets.
* Correctly interpret DEM NoData values and document the handling of
  missing elevation information.
* Document the supported horizontal and vertical coordinate reference
  systems, spatial resolutions, pixel registration conventions and
  any requirements on the spatial alignment of the DEM.
* Document the required spatial coverage of the DEM, including any
  additional coverage needed for terrain correction and shadow detection.
* Support terrain correction of acquisitions crossing the antimeridian.
* Allow the DEM resampling method and oversampling factor to be
  configured where applicable.

The DEM preparation strategy depends on the requirements and capabilities
of the SAR processor. The DEM may be supplied in geographic or projected
coordinates and its grid may be independent of or identical to the
target grid of the geocoded SAR product. No particular DEM preparation
strategy is prescribed.

Support for both geographic and projected coordinate reference systems
as well as both PixelIsArea and PixelIsPoint registration conventions
is desirable. Where a particular coordinate reference system or pixel
registration convention is required by the SAR processor, the ARD
processing framework or the processor-specific adapter may prepare
the DEM accordingly.

The conversion between pixel registration conventions should not
introduce unnecessary resampling or unintended changes in the spatial
location of the elevation samples.

Unnecessary resampling of elevation data, including resampling during
reprojection, should be avoided to preserve the original terrain
information and promote consistent terrain correction across neighboring
acquisitions and target grids.

Where supported by the processing algorithm, the spatial resolution and
alignment of the DEM should be independent of the output pixel spacing
and grid alignment of the geocoded SAR product.

3.3. Orbit and other auxiliary data
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Support the application of external orbit state vectors (OSVs) for the
  respective SAR mission.
* Prefer the possibility to explicitly specify local orbit files or a local
  repository of orbit files.
* Allow configuration of permitted orbit quality levels and fallback
  behaviour where multiple orbit products are available.
* Identify the orbit data actually used, including any fallback to less
  accurate or source-product orbit information.
* Support the use of mission-specific auxiliary calibration or correction
  data, where applicable, and identify the data used.
* Support offline processing when all necessary input and auxiliary data
  are available locally.

4. SAR processing functionality
-------------------------------

4.1. Common processing functionality for NRB
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The processor provides the following functionality as applicable to the
supported source products:

* Orbit state vector correction.
* Sensor-specific absolute radiometric calibration.
* Thermal noise removal, where applicable and supported by the available
  calibration and noise information.
* Multilooking or equivalent spatial averaging in the linear intensity
  domain, with configurable range and azimuth look factors where applicable.
* Area-based Radiometric Terrain Correction (RTC) using a DEM, as described
  by :cite:t:`sprs-small_2011` and :cite:t:`sprs-shiroma.etal_2022`,
  or a scientifically equivalent method.
* Generation of radiometrically terrain-corrected gamma nought backscatter.
* DEM-assisted geometric terrain correction based on the SAR acquisition
  geometry, e.g. Range-Doppler geocoding.

Generation of terrain-corrected and ellipsoid-normalized sigma nought
backscatter, configurable edge cleaning and optional speckle filtering
are desirable complementary capabilities.

The processor may combine multiple processing steps into one operation.
A particular implementation, processing order or intermediate file format
is not prescribed, provided that the output satisfies the scientific and
geometric requirements. Processing that solely applies an incidence-angle
correction is not considered equivalent to area-based RTC.

4.2. Sentinel-1-specific functionality
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Ground Range Detected (GRD) products:

* Removal of GRD border noise, accounting for the characteristics of the
  respective source product.
* Assembly and subsetting of consecutive GRD slices in radar geometry to
  allow azimuth buffering of the main source product.
* Support buffering using preceding and/or subsequent slices of the same
  datatake, including handling of missing neighboring slices at the
  beginning or end of an acquisition.
* Preserve the radiometric calibration, acquisition geometry and relevant
  annotation information during assembly and subsetting.
* Apply buffering consistently to measurement and annotation data to avoid
  gaps and discontinuities when independently processed slices are mosaicked.

SLC products (where supported):

* Support TOPS debursting and handling of sub-swath and burst boundaries for
  Interferometric Wide Swath (IW) and Extra Wide Swath (EW) acquisitions.
* Support conversion of complex samples to calibrated intensity and
  appropriate spatial averaging for NRB generation.

Support for additional mission-specific corrections, such as Extended
Timing Annotation Dataset (ETAD) corrections, is desirable where relevant.

4.3. Other mission-specific functionality
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For missions such as ERS and Envisat, the processor accounts for the
mission-specific source product geometry, calibration procedures, orbit
products and acquisition modes. Applicable corrections and limitations
are documented. Further mission-specific requirements may be added as
additional processors and missions are integrated.

5. Geocoding and gridding
-------------------------

* Allow specification of the target coordinate reference system (CRS), at
  least WGS84 UTM zones in both hemispheres within the supported geographic
  coverage.
* Allow specification of the target pixel spacing in map units.
* Allow specification of the output region or bounding box, including
  its coordinate reference system and coordinate ordering.
* Allow exact alignment to an externally defined pixel grid, including a
  grid origin or equivalent affine transformation and pixel registration.
* Support processing the same source product onto multiple target grids,
  e.g. for scenes intersecting multiple UTM zones.
* Ensure spatial co-registration of measurement and annotation layers.
* Use resampling methods appropriate to the respective data type, in
  particular categorical masks and angular quantities.
* Support spatial subsetting in radar geometry where needed for efficient
  geocoding while retaining sufficient surrounding data for interpolation
  and terrain correction.
* Support the PixelIsArea convention for geocoded measurement and
  annotation layers.
* Allow the alignment of the output raster grid to be defined
  with respect to the upper-left pixel corner.
* Ensure consistent pixel registration and spatial alignment across
  all measurement and annotation layers.

The target grid may be specified explicitly through CRS, pixel spacing,
spatial extent and grid alignment parameters or implicitly by supplying a
georeferenced reference raster. In either case, the output grid must be
aligned with the requested grid; it may cover a smaller extent if the
requested region is not fully covered by the acquisition and this behaviour
is documented.

Support for scenes crossing the antimeridian or the equator, independent
configuration of DEM and image resampling methods, and reuse of geometric
transformations between polarization channels are desirable.

The SAR processor does not need to implement the Military Grid Reference
System (MGRS) tiling scheme itself. The ARD framework defines the required
reference grids and performs final tile extraction and mosaicking.

6. Output datasets
------------------

6.1. General output requirements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Provide output datasets in a GDAL-readable raster format, preferably
  GeoTIFF or ENVI with the required accompanying metadata.
* Provide correct CRS information, geotransformation and raster dimensions.
* Prefer north-up rasters with consistent pixel registration.
* Store backscatter measurements in linear intensity (power), not amplitude
  or decibel scale, using sufficient numerical precision (preferably
  32-bit floating-point values or higher).
* Provide unambiguous NoData values or valid-data masks. Distinguish invalid
  pixels from physically meaningful low or zero backscatter values.
* Document any clipping or other treatment of non-positive values after
  thermal noise removal.
* Allow unambiguous identification of measurement types, polarization
  channels and annotation layers.
* Prefer independent access to individual layers and configurable selection
  of output datasets.
* Avoid irreversible quantization or lossy compression of intermediate
  results unless explicitly configured and documented.

Final product encoding, including Cloud Optimized GeoTIFF (COG) generation,
compression and overviews, is the responsibility of the ARD framework.

6.2. Backscatter measurement layers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The primary NRB measurement is radiometrically terrain-corrected gamma
nought, :math:`\gamma^0_T`, for each processed polarization channel.

Additional desirable measurements are terrain-corrected sigma nought,
:math:`\sigma^0_T`, and, where useful for other applications,
ellipsoid-normalized sigma nought, :math:`\sigma^0_E`. These quantities
must be distinguished explicitly in the output or accompanying metadata.

6.3. Annotation layers
~~~~~~~~~~~~~~~~~~~~~~

The following annotation layers are desirable. Their necessity for a
particular ARD product is determined by the corresponding product
specification and applicable CEOS-ARD requirements.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Annotation layer
     - Description
   * - Local incidence angle
     - Angle between the local terrain surface normal and the direction
       towards the radar, in degrees.
   * - Ellipsoid incidence angle
     - Incidence angle relative to the reference ellipsoid normal, in degrees.
   * - Projected local incidence angle
     - Incidence angle using the terrain normal projected into the radar
       range plane; the exact convention is documented by the processor.
   * - Layover-shadow mask
     - Identification of terrain affected by radar layover and/or shadow.
   * - Local contributing area
     - Scattering area or area normalization factor used in RTC, with its
       reference area and units explicitly documented.
   * - Noise power
     - Polarization-specific calibrated noise-equivalent backscatter, e.g.
       noise-equivalent sigma nought (NESZ), where available. The
       normalization reference and units are documented.
   * - Gamma-to-sigma conversion factor
     - Dimensionless factor for conversion from RTC gamma nought to RTC
       sigma nought.
   * - Sigma-to-gamma conversion factor
     - Dimensionless factor for conversion from a specified sigma nought
       measurement to RTC gamma nought.
   * - Range look direction angle
     - Horizontal look direction in degrees, with reference north, rotation
       convention and direction (sensor-to-ground or ground-to-sensor)
       explicitly defined.
   * - Valid-data mask
     - Identification of pixels covered by valid measurement data.

All annotation layers are spatially consistent with their corresponding
measurements. The processor documents their physical meaning, units,
normalization, valid value range and NoData representation. Where relevant,
it also documents whether an annotation is polarization-dependent.

6.4. Annotation conventions
~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Backscatter conversion factors**

The gamma-to-sigma conversion factor for terrain-corrected measurements is
expressed in the linear intensity domain:

.. math::

   R_{\gamma\rightarrow\sigma} = \frac{\sigma^0_T}{\gamma^0_T}

.. math::

   \sigma^0_T = \gamma^0_T R_{\gamma\rightarrow\sigma}

A factor involving ellipsoid-normalized sigma nought instead of
terrain-corrected sigma nought represents a different physical quantity.
The numerator, denominator and multiplication or division convention must
therefore be explicitly identified. The reverse conversion factor is only
the reciprocal if it relates the same two quantities.

**Local contributing area**

The local contributing area is expressed as the dimensionless ratio
of the terrain-dependent gamma reference area to the beta reference
area:

.. math::

    \hat{A}_\gamma = \frac{A_\gamma}{A_\beta}
                   = \frac{\beta^0}{\gamma^0_T}

This quantity represents the area normalization factor used to convert
beta nought to terrain-flattened gamma nought in radar geometry.

This definition is consistent with the Scattering Area Image
specified in the CEOS-ARD SAR Product Family Specification
:cite:`sprs-ceos_2026`.

The SAR processor may provide this quantity directly or provide an
alternative representation from which it can be derived by the
processor-specific adapter.

The processor documents the relationship between the provided area
layer and the radiometric correction, including the reference area,
units and any normalization applied.

**Layover-shadow mask**

The mask should distinguish valid areas not affected by layover or shadow,
layover, shadow, simultaneous layover and shadow, and unavailable data.
The encoding may be processor-specific provided that all supported classes
and their numerical values or bit assignments are documented.

The final ARD acquisition ID layer, water body mask integration and other
product-specific layers derived independently of SAR processing are generally
handled by the ARD framework.

7. Processing configuration
---------------------------

The following parameters should be externally configurable where applicable.
The names, data types and native representation may be processor-specific.

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Parameter
     - Purpose
   * - Backscatter measurement type
     - Selection of the radiometric normalization of the output.
   * - Polarization channels
     - Selection of polarization channels to process.
   * - Target grid and region
     - CRS, pixel spacing, output extent and alignment.
   * - Range and azimuth looks
     - Control of spatial averaging, where explicit look factors apply.
   * - External DEM and orbit data
     - Control of auxiliary data used during processing.
   * - Orbit quality and fallback policy
     - Control of permitted orbit data and behaviour when unavailable.
   * - DEM resampling method
     - Interpolation of elevation data.
   * - Image resampling method
     - Interpolation of measurement data during geocoding.
   * - RTC oversampling or equivalent accuracy parameter
     - Control of the numerical sampling of terrain area, if applicable.
   * - Neighboring scenes and buffer size
     - Sentinel-1 GRD azimuth buffering.
   * - Correction and filtering options
     - Enable or disable optional processing steps, including edge cleaning
       and speckle filtering; configure their parameters.
   * - Annotation layer selection
     - Restrict processing to the required supplementary outputs.
   * - Output and temporary directories
     - Control of intermediate and final processor output locations.
   * - Resource and cleanup options
     - Control of threads, memory or cache usage and intermediate files.
   * - Processor-specific options
     - Access to additional relevant functionality not covered by the
       common configuration.

The processor or adapter validates supplied parameters and reports
unsupported or incompatible options. Scientifically relevant defaults and
any automatically determined parameters are documented. Requested options
must not be silently ignored.

8. Metadata and provenance
--------------------------

The processor makes available the information needed by the ARD framework
for product metadata generation, scientific traceability and reproduction
of processing results. This information may be obtained through an API,
a machine-readable report, native product metadata or a saved processing
configuration.

The following processing information is particularly relevant:

* Processor name, software version and relevant module versions.
* Source product identifiers and polarization channels processed.
* Orbit data actually used, including file identifiers and quality level.
* DEM and other auxiliary datasets actually used, where the processor
  selects or modifies them.
* Radiometric calibration, thermal noise removal, border noise removal,
  terrain correction and other corrections applied.
* Multilooking or spatial averaging applied, including actual range and
  azimuth look factors where applicable.
* Geocoding and resampling methods, relevant RTC settings and other
  effective processing parameters.
* Speckle filtering and edge cleaning applied, including their parameters.
* Warnings, fallback strategies and processing limitations affecting the
  quality or interpretation of the results.

Processing metadata describes the effective configuration rather than only
the requested configuration. In particular, additional multilooking factors
applied during processing are distinguished from the nominal looks of the
Level-1 product and the equivalent number of looks (ENL). Where explicit
look factors do not apply, the spatial averaging method is described instead.

References to the implemented algorithms and available radiometric and
geometric validation results should be provided. Information already known
to the ARD framework, such as externally prepared auxiliary dataset
identifiers, need not be duplicated if its actual use is unambiguous.

The processor does not need to generate final STAC, XML or CEOS-ARD product
metadata. These are assembled by the ARD framework.

9. Operational requirements
---------------------------

The processor is intended for systematic, large-scale ARD generation on
High-Performance Computing (HPC) infrastructure as well as local systems.

* Support concurrent execution of independent processing instances without
  interference or corruption of shared auxiliary data or caches.
* Allow specification of output and working directories, including local
  scratch storage for intermediate products.
* Respect CPU and memory resources allocated to the processing job, with
  configurable thread counts, cache sizes or chunk sizes where applicable.
* Prefer execution on CPU-only systems; optional GPU acceleration is
  desirable where available.
* Support configurable retention or cleanup of intermediate products and,
  where feasible, reuse of expensive intermediate results.
* Provide diagnostic logging and progress information suitable for batch
  execution.
* Avoid modification of source products and shared auxiliary datasets.
* Allow isolation of processor-specific caches and configuration directories
  where necessary for concurrent execution.
* Support non-interactive licensing and authentication if required, without
  exposing credentials in processing logs or metadata.
* Report unsuccessful processing and allow incomplete output to be
  distinguished from successfully completed results.

The ARD framework remains responsible for scheduling jobs, assigning
resources and managing the archive. Direct integration of the SAR processor
with a particular workload manager, such as Slurm, is not required.

10. Quality assurance and reproducibility
-----------------------------------------

The processor provides sufficient information and means to assess the
scientific quality and operational reliability of the processing results.

* Document the scientific basis of the implemented radiometric and geometric
  algorithms, including known limitations and artefacts.
* Provide available validation results concerning absolute and relative
  radiometric accuracy and geometric accuracy.
* Provide reference datasets or reproducible processing examples where
  feasible.
* Produce numerically reproducible results for identical inputs, auxiliary
  data, software versions and processing settings, within documented
  tolerances.
* Report changes between software versions that may affect the scientific
  properties of output datasets.
* Detect invalid configurations and processing failures rather than silently
  returning incomplete or misleading results.

A processor-independent validation suite is envisaged to assess new
integrations. Candidate test scenarios include:

.. list-table::
   :header-rows: 1
   :widths: 43 57

   * - Scenario
     - Verification objective
   * - Flat and mountainous terrain
     - Radiometric calibration, RTC and geometric accuracy.
   * - Consecutive Sentinel-1 GRD slices
     - Buffering, absence of artificial gaps and seam consistency.
   * - Scene intersecting multiple target UTM zones
     - Output CRS, extent and grid alignment.
   * - Overlapping and dual-polarization acquisitions
     - Grid consistency and measurement/annotation co-registration.
   * - Terrain affected by layover or shadow
     - Mask classification and consistency with valid-data coverage.
   * - Very low backscatter and missing elevation data
     - Noise correction and NoData handling.
   * - Missing precise orbit data and offline processing
     - Auxiliary data selection, fallback and failure handling.
   * - Concurrent processing and interrupted jobs
     - Isolation, output integrity and safe retry behaviour.
   * - Repeated processing with identical settings
     - Numerical reproducibility.
   * - Representative legacy SAR products
     - Mission-specific calibration and geometry, where supported.

Quantitative accuracy thresholds, test data and numerical comparison
criteria are to be defined separately, taking into account the applicable
CEOS-ARD product specification :cite:`sprs-ceos_2026` and mission-specific
performance.

References
----------

.. bibliography::
   :style: plain
   :keyprefix: sprs-
   :labelprefix: SPRS-
   :filter: docname in docnames