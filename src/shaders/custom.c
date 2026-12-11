/*
 * This file is part of libplacebo.
 *
 * libplacebo is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * libplacebo is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with libplacebo. If not, see <http://www.gnu.org/licenses/>.
 */

#include "shaders.h"

#include <libplacebo/shaders/custom.h>

// Markers stay within the custom body's lexical scope. Parse even when
// profiling is disabled so malformed annotations fail consistently.
static bool custom_profile_body(pl_shader sh, const char *body)
{
    if (!strstr(body, "//!PROFILE_")) {
        size_t len = strlen(body);
        if (!len)
            return true;
        if (body[len - 1] == '\n')
            GLSL("%s", body);
        else
            GLSL("%s\n", body);
        return true;
    }

    unsigned section = 0;
    bool open = false;
    while (*body) {
        const char *end = strchr(body, '\n');
        if (!end) end = body + strlen(body);
        const char *start = body;
        while (start < end && (*start == ' ' || *start == '\t')) start++;
        const char *trim = end;
        while (trim > start && (trim[-1] == ' ' || trim[-1] == '\t' || trim[-1] == '\r')) trim--;
        const char begin[] = "//!PROFILE_BEGIN";
        const char finish[] = "//!PROFILE_END";
        if (trim - start >= sizeof(begin) - 1 &&
            !strncmp(start, begin, sizeof(begin) - 1) &&
            (trim - start == sizeof(begin) - 1 || start[sizeof(begin) - 1] == ' ' ||
             start[sizeof(begin) - 1] == '\t')) {
            const char *name = start + sizeof(begin) - 1;
            while (name < trim && (*name == ' ' || *name == '\t')) name++;
            if (open || name == trim) {
                PL_ERR(sh, "Invalid custom shader profile begin (nested or empty)");
                return false;
            }
            char *label = pl_strndup0(NULL, name, trim - name);
            section = pl_shader_profile_begin(sh, label);
            pl_free(label);
            open = true;
        } else if (trim - start == sizeof(finish) - 1 &&
                   !strncmp(start, finish, sizeof(finish) - 1)) {
            if (!open) {
                PL_ERR(sh, "Custom shader profile end has no begin");
                return false;
            }
            pl_shader_profile_end(sh, section);
            open = false;
        } else {
            GLSL("%.*s\n", (int) (end - body), body);
        }
        body = *end ? end + 1 : end;
    }
    if (open) {
        PL_ERR(sh, "Custom shader profile begin has no end");
        return false;
    }
    return true;
}

bool pl_shader_custom(pl_shader sh, const struct pl_custom_shader *params)
{
    if (params->compute) {
        int bw = PL_DEF(params->compute_group_size[0], 16);
        int bh = PL_DEF(params->compute_group_size[1], 16);
        bool flex = !params->compute_group_size[0] ||
                    !params->compute_group_size[1];
        if (!sh_try_compute(sh, bw, bh, flex, params->compute_shmem))
            return false;
    }

    if (!sh_require(sh, params->input, params->output_w, params->output_h))
        return false;

    sh->output = params->output;

    for (int i = 0; i < params->num_variables; i++) {
        struct pl_shader_var sv = params->variables[i];
        GLSLP("#define %s "$"\n", sv.var.name, sh_var(sh, sv));
    }

    for (int i = 0; i < params->num_descriptors; i++) {
        struct pl_shader_desc sd = params->descriptors[i];
        GLSLP("#define %s "$"\n", sd.desc.name, sh_desc(sh, sd));
    }

    for (int i = 0; i < params->num_vertex_attribs; i++) {
        struct pl_shader_va sva = params->vertex_attribs[i];
        GLSLP("#define %s "$"\n", sva.attr.name, sh_attr(sh, sva));
    }

    for (int i = 0; i < params->num_constants; i++) {
        struct pl_shader_const sc = params->constants[i];
        GLSLP("#define %s "$"\n", sc.name, sh_const(sh, sc));
    }

    if (params->prelude)
        GLSLP("// pl_shader_custom prelude: \n%s\n", params->prelude);
    if (params->header)
        GLSLH("// pl_shader_custom header: \n%s\n", params->header);

    if (params->description)
        sh_describef(sh, "%s", params->description);

    if (params->body) {
        const char *output_decl = "";
        if (params->output != params->input) {
            switch (params->output) {
            case PL_SHADER_SIG_NONE: break;
            case PL_SHADER_SIG_COLOR:
                output_decl = "vec4 color = vec4(0.0);";
                break;

            case PL_SHADER_SIG_SAMPLER:
                pl_unreachable();
            }
        }

        GLSL("// pl_shader_custom\n%s\n{\n", output_decl);
        if (!custom_profile_body(sh, params->body))
            return false;
        GLSL("}\n");
    }

    return true;
}
