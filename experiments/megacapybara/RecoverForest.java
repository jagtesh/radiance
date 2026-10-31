// Selected original x86-64 functions -> inspection-only decompiler output.
// Run in Ghidra headless; never loads the original executable into a process.
// @category MegaCapybara
import ghidra.app.script.GhidraScript;
import ghidra.app.decompiler.DecompInterface;
import ghidra.app.decompiler.DecompileResults;
import ghidra.program.model.address.Address;
import ghidra.program.model.address.AddressSet;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.Parameter;
import ghidra.program.model.listing.ParameterImpl;
import ghidra.program.model.data.*;
import ghidra.program.model.symbol.SourceType;
import java.util.ArrayList;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

public class RecoverForest extends GhidraScript {
    public void run() throws Exception {
        String[] args = getScriptArgs();
        Path output = Path.of(args[1]);
        Files.createDirectories(output);
        Address base = currentProgram.getImageBase();
        println("RECOVERY image base " + base);
        // Bound each imported method by the ELF symbol's exact extent. Keep cold clones as
        // separate functions rather than following error paths into neighbouring methods.
        for (String line : Files.readAllLines(Path.of(args[0]))) {
            String[] fields = line.split("\t");
            Address address = base.add(Long.parseUnsignedLong(fields[1], 16));
            disassemble(address);
            Function f = getFunctionAt(address);
            if (f == null) f = createFunction(address, fields[0]);
            if (f != null) f.setBody(new AddressSet(address,
                address.add(Long.parseUnsignedLong(fields[2], 16) - 1)));
            if (f != null && fields.length > 3) {
                String[] types = fields[3].split(":");
                if (!types[0].equals("?")) f.setReturnType(type(types[0]), SourceType.USER_DEFINED);
                ArrayList<Parameter> params = new ArrayList<>();
                int i = 0;
                for (String t : types[1].split(","))
                    params.add(new ParameterImpl("arg" + i++, type(t), currentProgram));
                f.replaceParameters(params, Function.FunctionUpdateType.DYNAMIC_STORAGE_ALL_PARAMS,
                    true, SourceType.USER_DEFINED);
            }
        }
        Function stackFail = getFunctionAt(base.add(0x2edd0));
        if (stackFail == null) { disassemble(base.add(0x2edd0)); stackFail = createFunction(base.add(0x2edd0), "stack_fail"); }
        if (stackFail != null) stackFail.setNoReturn(true);
        DecompInterface decompiler = new DecompInterface();
        decompiler.openProgram(currentProgram);
        for (String line : Files.readAllLines(Path.of(args[0]))) {
            String[] fields = line.split("\t");
            String label = fields[0];
            Address address = base.add(Long.parseUnsignedLong(fields[1], 16));
            Function function = getFunctionAt(address);
            if (function == null) {
                disassemble(address);
                function = createFunction(address, label);
            }
            if (function == null) {
                Files.writeString(output.resolve(label + ".error"), "No function at " + address);
                continue;
            }
            DecompileResults result = decompiler.decompileFunction(function, 90, monitor);
            if (result.decompileCompleted()) {
                Files.writeString(output.resolve(label + ".c"),
                    "/* Inspection output; not recovered author source or a portable ABI. */\n" +
                    "/* Original offset: 0x" + fields[1] + "; mapped address: " + address + " */\n" +
                    result.getDecompiledFunction().getC());
                println("RECOVERY done " + label);
            } else {
                Files.writeString(output.resolve(label + ".error"), result.getErrorMessage());
                println("RECOVERY failed " + label + " " + result.getErrorMessage());
            }
        }
        decompiler.dispose();
    }
    DataType type(String code) {
        switch (code) {
            case "d": return DoubleDataType.dataType;
            case "f": return FloatDataType.dataType;
            case "u": return UnsignedLongLongDataType.dataType;
            case "p": return PointerDataType.dataType;
            case "i": return IntegerDataType.dataType;
            case "b": return BooleanDataType.dataType;
            case "v": return VoidDataType.dataType;
            default: return PointerDataType.dataType;
        }
    }
}
