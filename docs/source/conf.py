import sys
import os
import datetime
from importlib.metadata import version as get_version

# -- Project information -----------------------------------------------------

project = 'cesard'
authors = 'the cesard developers'
year = datetime.datetime.now().year
copyright = ' (c) 2021-{}, {}'.format(year, authors)

# The full version, including alpha/beta/rc tags.
version_full = get_version(project)
# The short X.Y version.
version = '.'.join(version_full.split('.')[:2])
# release is automatically added to the LaTeX document title and header.
release = version_full

# -- General Sphinx configuration -------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here.
sys.path.insert(0, os.path.abspath('..'))

# If your documentation needs a minimal Sphinx version, state it here.
needs_sphinx = '1.6'

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.autosummary',
    'sphinx.ext.intersphinx',
    'sphinxcontrib.bibtex',
    'sphinx_autodoc_typehints',
]

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# The suffix of source filenames.
source_suffix = {'.rst': 'restructuredtext'}

# The master toctree document.
master_doc = 'index'

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
exclude_patterns = ['_build']

# The name of the Pygments (syntax highlighting) style to use.
pygments_style = 'sphinx'

# Warn about references where the target cannot be found.
nitpicky = True

# -- sphinx.ext.autodoc ------------------------------------------------------

autodoc_mock_imports = [
    'asf_search',
    'lxml',
    'multiformats',
    'pyproj',
    'pyroSAR',
    'pystac',
]

# Let sphinx-autodoc-typehints do all type rendering.
autodoc_typehints = 'none'

# autodoc_default_flags = ['members']


# -- sphinx.ext.napoleon -----------------------------------------------------

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = False
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = True
napoleon_use_admonition_for_examples = False
napoleon_use_admonition_for_notes = False
napoleon_use_admonition_for_references = False
napoleon_use_ivar = False
napoleon_use_param = True
napoleon_use_rtype = False  # using python typing so conversion from docstring typing is not needed

# -- sphinx.ext.autosummary --------------------------------------------------

autosummary_generate = True

# -- sphinx.ext.intersphinx --------------------------------------------------

intersphinx_mapping = {
    'multiformats': ('https://multiformats.readthedocs.io/en/stable', None),
    'numpy': ('https://numpy.org/doc/stable', None),
    'osgeo': ('https://gdal.org/en/stable', None),
    'pyproj': ('https://pyproj4.github.io/pyproj/stable', None),
    'pyroSAR': ('https://pyrosar.readthedocs.io/en/latest', None),
    'python': ('https://docs.python.org/3', None),
    's1ard': ('https://s1ard.readthedocs.io/en/latest', None),
    'scipy': ('https://docs.scipy.org/doc/scipy', None),
    'spatialist': ('https://spatialist.readthedocs.io/en/latest', None),
}

# -- sphinx_autodoc_typehints -----------------------------------------------

# True (the extension default): render return types as a separate :rtype: block.
# False: render the type inline with the return description.
typehints_use_rtype = False
typehints_use_signature = False
typehints_use_signature_return = False
typehints_fully_qualified = False

# -- sphinxcontrib.bibtex ----------------------------------------------------

bibtex_bibfiles = ['references.bib']

# -- Other optional Sphinx settings -----------------------------------------

# source_encoding = 'utf-8-sig'
# language = None
# today = ''
# today_fmt = '%B %d, %Y'
# default_role = None
# add_function_parentheses = True
# add_module_names = True
# show_authors = False
# modindex_common_prefix = []
# keep_warnings = False


# -- Options for HTML output ----------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
html_theme = 'sphinx_rtd_theme'

# Theme options are theme-specific and customize the look and feel of a theme
# further.  For a list of options available for each theme, see the
# documentation.
# html_theme_options = {}

# Add any paths that contain custom themes here, relative to this directory.
# html_theme_path = []

# The name for this set of Sphinx documents.  If None, it defaults to
# "<project> v<release> documentation".
# html_title = None

# A shorter title for the navigation bar.  Default is the same as html_title.
# html_short_title = None

# The name of an image file (relative to this directory) to place at the top
# of the sidebar.
# html_logo = None

# The name of an image file (within the static path) to use as favicon of the
# docs.  This file should be a Windows icon file (.ico) being 16x16 or 32x32
# pixels large.
# html_favicon = None

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
# html_static_path = ['_static']

# Add any extra paths that contain custom files (such as robots.txt or
# .htaccess) here, relative to this directory. These files are copied
# directly to the root of the documentation.
# html_extra_path = []

# If not '', a 'Last updated on:' timestamp is inserted at every page bottom,
# using the given strftime format.
# html_last_updated_fmt = '%b %d, %Y'

# If true, SmartyPants will be used to convert quotes and dashes to
# typographically correct entities.
# html_use_smartypants = True

# Custom sidebar templates, maps document names to template names.
# html_sidebars = {}

# Additional templates that should be rendered to pages, maps page names to
# template names.
# html_additional_pages = {}

# If false, no module index is generated.
# html_domain_indices = True

# If false, no index is generated.
html_use_index = True

# If true, the index is split into individual pages for each letter.
# html_split_index = False

# If true, links to the reST sources are added to the pages.
# html_show_sourcelink = True

# If true, "Created using Sphinx" is shown in the HTML footer. Default is True.
# html_show_sphinx = True

# If true, "(C) Copyright ..." is shown in the HTML footer. Default is True.
# html_show_copyright = True

# If true, an OpenSearch description file will be output, and all pages will
# contain a <link> tag referring to it.  The value of this option must be the
# base URL from which the finished HTML is served.
# html_use_opensearch = ''

# This is the file name suffix for HTML files (e.g. ".xhtml").
# html_file_suffix = None

# Output file base name for HTML help builder.
htmlhelp_basename = '{}doc'.format(project)

# -- Options for LaTeX output ---------------------------------------------

latex_elements = {
    # The paper size ('letterpaper' or 'a4paper').
    'papersize': 'a4paper',
    
    # The font size ('10pt', '11pt' or '12pt').
    'pointsize': '10pt',
    
    # Additional stuff for the LaTeX preamble.
    'preamble': r'''
    \setcounter{tocdepth}{2}
    \setlength{\headheight}{27pt}
    ''',
    
    # disable floating
    'figure_align': 'H',
    
    # https://stackoverflow.com/questions/5422997/sphinx-docs-remove-blank-pages-from-generated-pdfs
    'extraclassoptions': 'openany,oneside'
}

########################################################################################
# full documentation

latex_documents = [
    (
        'index',
        f'{project}.tex',
        f'{project} Documentation',
        authors,
        'manual'
    ),
]
########################################################################################
# standalone specifications document

# master_doc = 'specifications/sar_processor_requirements'
#
# # Only read the SPRS source document.
# include_patterns = [f'{master_doc}.rst']
#
# # No API documentation needs to be generated.
# autosummary_generate = False
#
# # Append a bibliography to the standalone document.
# rst_epilog = """
# .. bibliography::
#    :style: plain
# """
#
# latex_documents = [
#     (
#         master_doc,
#         f'{project}_sprs.tex',
#         '', # get title from master_doc
#         authors,
#         'howto'
#     ),
# ]
########################################################################################

# The name of an image file (relative to this directory) to place at the top of
# the title page.
# latex_logo = None

# For "manual" documents, if this is true, then toplevel headings are parts,
# not chapters.
# latex_use_parts = False

# If true, show page references after internal links.
# latex_show_pagerefs = False

# If true, show URL addresses after external links.
# latex_show_urls = False

# Documents to append as an appendix to all manuals.
# latex_appendices = []

# If false, no module index is generated.
# latex_domain_indices = True


# -- Options for manual page output ---------------------------------------

# One entry per manual page. List of tuples
# (source start file, name, description, authors, manual section).
man_pages = [
    ('index',
     project,
     '{} Documentation'.format(project),
     [authors],
     1)
]

# If true, show URL addresses after external links.
# man_show_urls = False


# -- Options for Texinfo output -------------------------------------------

# Grouping the document tree into Texinfo files. List of tuples
# (source start file, target name, title, author,
#  dir menu entry, description, category)
texinfo_documents = [
    ('index',
     project,
     '{} Documentation'.format(project),
     authors,
     project,
     'A prototype processor for Sentinel-1 Analysis Ready Data (ARD) backscatter products.',
     'Miscellaneous'),
]

# Documents to append as an appendix to all manuals.
# texinfo_appendices = []

# If false, no module index is generated.
# texinfo_domain_indices = True

# How to display URL addresses: 'footnote', 'no', or 'inline'.
# texinfo_show_urls = 'footnote'

# If true, do not generate a @detailmenu in the "Top" node's menu.
# texinfo_no_detailmenu = False
