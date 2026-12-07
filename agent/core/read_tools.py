"""The reviewed list of tools Fred may call freely on the owner's MCP servers.

WHY: until 2026-11-28 the gate let any tool through on an attached server unless its NAME
looked like a write (capabilities.WRITE_TOOL_RE). An audit that day showed what a name
does not say: tools named like reads evaluated their input as Python (five maths servers),
wrote a file at a path the caller chose (paper downloads, model export, plots), started
GPU jobs, or took entries out of a store the owner shares with other programs. The design
decision the same day: a reviewed list per server in place of the name rule.

THE RULE: a tool on an outside server runs without asking only if it is listed here under
its server. Everything else needs the owner's tap on a card (ask_to_use_tool): tools that
write, send or spend, and equally tools nobody has reviewed yet, a server that is not
listed at all, and a tool a server gains in an update. Unknown means "ask", never "allow".

WHAT "READ" MEANS HERE: the call changes nothing that outlasts it on the owner's PC or in his
accounts, costs no money, and sends nothing of his anywhere except the question itself
(a search query, a prompt to a free model). Computing in memory counts as reading.
Deliberate exceptions, each Fred's by an earlier decision and each held by an input rule
that the gate applies in every waking (capabilities.INPUT_RULES): book_convert (writes its
cache; never the paid page reader), the paper downloads (their folder is fixed), every
tool that takes a web address (public addresses only).

HOW TO CHANGE IT: run tools/list_server_tools.py. It asks every server for its tools and
prints the ones not listed here, with their descriptions. Read the tool's source when its
input is free text or a path, then add it here or leave it to the card. Reviewed
2026-11-28 from the servers' own tool lists (258 tools on 30 servers), with the source read
for the sqlite, paper-search, book-reader, scicomp and maths servers.
"""
from __future__ import annotations

REVIEWED = "2026-11-29"


def _t(names: str) -> frozenset[str]:
    return frozenset(names.split())


READ_TOOLS: dict[str, frozenset[str]] = {
    "searxng": _t("searxng_web_search web_url_read"),
    "exa-search": _t("web_search_exa web_fetch_exa"),
    "fetch": _t("fetch"),
    "fetch-extended": _t("fetch_html fetch_json fetch_markdown fetch_readable fetch_txt "
                         "fetch_youtube_transcript"),
    "book-reader-mcp": _t("book_list book_info book_convert book_toc book_search "
                          "book_read_pages book_extract_math book_get_figure book_get_image "
                          "book_get_page_image"),
    "paper-search-mcp": _t(
        "search_arxiv search_biorxiv search_medrxiv search_pubmed search_google_scholar "
        "download_arxiv download_biorxiv download_medrxiv download_pubmed "
        "read_arxiv_paper read_biorxiv_paper read_medrxiv_paper read_pubmed_paper"),
    "scientific-papers": _t("fetch_content fetch_latest fetch_pdf_content fetch_top_cited "
                            "list_categories search_papers"),
    # runs with GITHUB_READ_ONLY: these 25 are all it offers
    "github": _t(
        "get_commit get_file_contents get_label get_latest_release get_me get_release_by_tag "
        "get_tag get_team_members get_teams issue_read list_branches list_commits "
        "list_issue_fields list_issue_types list_issues list_pull_requests list_releases "
        "list_repository_collaborators list_tags pull_request_read search_code "
        "search_commits search_issues search_pull_requests search_repositories"),
    # read_query refuses anything that does not start with SELECT (server source)
    "sqlite-mcp": _t("read_query list_tables describe_table"),
    "duckdb-mcp": _t("list_databases list_tables list_columns"),
    "chroma-mcp": _t("chroma_list_collections chroma_get_collection_info "
                     "chroma_get_collection_count chroma_get_documents chroma_peek_collection "
                     "chroma_query_documents"),
    # not list_files / read_notebook / read_cell: they take a path and read what is there,
    # outside Fred's file jail (audit, 2026-12-02); a notebook is read with read_file.
    "jupyter-mcp": _t("list_kernels list_notebooks"),
    # simulations held in the server's memory; rendering and loading files are left out.
    # Also left out, read in the source on 2026-11-29: tools that answer with fixed made-up
    # numbers whatever they are given (compute_rdf, analyze_temperature, density_field,
    # detect_phase_transition, and run_npt, which has no pressure control). scicomp-neural
    # is not listed at all for the same reason: its training, evaluation, metrics and model
    # summary are placeholders, and nothing in it computes.
    "scicomp-molecular": _t(
        "info list_distributions create_particles add_potential run_md run_nvt "
        "get_trajectory compute_msd"),
    "sequential-thinking": _t("sequentialthinking"),
    # The four servers that ran text as code until their repair of 2026-11-28
    # (capabilities.REPAIRED_SERVERS). Listed from the audit of that repair: every place
    # that takes text goes through the validator; nothing listed writes a file.
    "sympy-mcp": _t(
        "intro intro_many introduce_expression print_latex_expression "
        "solve_algebraically solve_linear_system solve_nonlinear_system introduce_function "
        "dsolve_ode pdsolve_pde create_predefined_metric search_predefined_metrics "
        "calculate_tensor create_custom_metric print_latex_tensor simplify_expression "
        "integrate_expression differentiate_expression create_coordinate_system "
        "create_vector_field calculate_curl calculate_divergence calculate_gradient "
        "convert_to_units quantity_simplify_units reset_state create_matrix "
        "matrix_determinant matrix_inverse matrix_eigenvalues matrix_eigenvectors "
        "substitute_expression"),
    "z3-prover": _t("solve_constraint_problem analyze_relationships "
                    "simple_constraint_solver simple_relationship_analyzer"),
    # not create_array / matrix_multiply (large results are written to disk)
    "scicomp-math": _t("info symbolic_solve symbolic_diff symbolic_integrate "
                       "symbolic_simplify solve_linear_system fft ifft optimize_function "
                       "find_roots"),
    # not render_video / visualize_potential (write where the caller says) and not the
    # solve_schrodinger jobs
    "scicomp-quantum": _t("info create_lattice_potential create_custom_potential "
                          "create_gaussian_wavepacket create_plane_wave get_task_status "
                          "get_simulation_result analyze_wavefunction"),
}


def is_read(server: str, tool: str) -> bool:
    """True when this tool is on the reviewed list of its server."""
    return tool in READ_TOOLS.get(server, frozenset())
