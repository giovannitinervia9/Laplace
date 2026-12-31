# Compiles exponential-plain with the kit alone and fits with it: -DKIT -DCOMPILER -DWRITE_UNIT -DPROGRAM -DOUT -DSUFFIX.
# The kit is moved first, so that a path of the build left in it would be seen, to a folder with spaces and letters that are not
# ASCII. The assembler and the linker of Rtools read a path in the code page of Windows, which has no Greek letter in Western
# Europe: the command runs in the folder of the library and names every file from there. The folder of temporary files, whose
# whole path they are given, has only a letter of that code page.
file(REMOVE_RECURSE ${OUT})
set(folder "${OUT}/the kit of Nicolò Ωλ")
file(MAKE_DIRECTORY "${folder}/work" "${OUT}/temporary files of Nicolò")
file(COPY ${KIT} DESTINATION "${folder}")
get_filename_component(name ${KIT} NAME)
set(ENV{TMP} "${OUT}/temporary files of Nicolò")
set(ENV{TEMP} "$ENV{TMP}")
set(ENV{TMPDIR} "$ENV{TMP}")
file(STRINGS "${folder}/${name}/compiler_version" expected)
execute_process(COMMAND ${COMPILER} -dumpversion OUTPUT_VARIABLE version COMMAND_ERROR_IS_FATAL ANY)
if(NOT version MATCHES "^${expected}([.]|[\r\n]|$)")
  message(FATAL_ERROR "the kit is for the major version ${expected}, and the compiler is ${version}")
endif()
set(kit ../${name})
set(source law.cpp)
set(output ./law${SUFFIX})
execute_process(COMMAND ${WRITE_UNIT} exponential-plain ${source} WORKING_DIRECTORY "${folder}/work" COMMAND_ERROR_IS_FATAL ANY)
file(STRINGS "${folder}/${name}/compile_arguments" arguments)
foreach(place IN ITEMS kit source output)
  string(REPLACE "{${place}}" "${${place}}" arguments "${arguments}")
endforeach()
execute_process(COMMAND ${COMPILER} ${arguments} WORKING_DIRECTORY "${folder}/work" COMMAND_ERROR_IS_FATAL ANY)
# A law takes from the archive only the objects that it calls: here all of them are linked, so that a function that the kit does
# not hold is seen.
execute_process(COMMAND ${COMPILER} -shared -fopenmp -Wl,--no-undefined -Wl,--whole-archive ${kit}/lib/liblaplace_law_library.a
  -Wl,--no-whole-archive ${kit}/lib/process_end.o ${kit}/lib/libkokkoscore.a -o ./whole${SUFFIX}
  WORKING_DIRECTORY "${folder}/work" COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND ${PROGRAM} ${output} WORKING_DIRECTORY "${folder}/work" TIMEOUT 60 COMMAND_ERROR_IS_FATAL ANY)
